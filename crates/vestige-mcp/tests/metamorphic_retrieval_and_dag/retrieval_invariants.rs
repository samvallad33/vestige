use super::*;

#[tokio::test]
async fn exact_handle_monotonicity_survives_distractor_growth_and_rejects_wrong_case() {
    let dir = tempdir().expect("tempdir");
    let storage = vestige_mcp::strata_memory::open(dir.path()).expect("open Strata");
    let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
    let output_config = OutputConfig::default();

    let target_tag = "meta:exact-anchor-v72";
    let wrong_case_tag = "META:EXACT-ANCHOR-V72";
    let target_content =
        "Target invariant record for exact-handle monotonicity verification under distractor load.";
    let id_t = save_fact(&storage, &cognitive, target_content, &[target_tag])
        .await
        .expect("save target memory T");
    let mut all_ids = vec![id_t.clone()];

    // Prefix of length 12 must resolve uniquely when 0 distractors are present.
    let prefix_12 = id_t
        .get(..12)
        .expect("Strata memory id has at least 12 ASCII chars")
        .to_string();

    let milestones: [usize; 3] = [0, 10, 30];
    let mut distractors_inserted = 0usize;

    for target_distractors in milestones {
        while distractors_inserted < target_distractors {
            let idx = distractors_inserted;
            let distractor_tag = format!("distractor:noise-{idx}");
            // Deliberately include overlapping prose words without the exact tag handle.
            let distractor_content = format!(
                "Distractor memory #{idx} discussing exact anchor v72 monotonicity noise token-{idx}."
            );
            let d_id = save_fact(
                &storage,
                &cognitive,
                &distractor_content,
                &[&distractor_tag],
            )
            .await
            .expect("save distractor");
            all_ids.push(d_id);
            distractors_inserted += 1;
        }

        // 1. Exact ID `id_t` ALWAYS resolves T as #1.
        let by_id = recall_handle(&storage, &cognitive, &output_config, &id_t)
            .await
            .expect("recall by exact ID");
        assert_eq!(
            by_id.get("exact").and_then(Value::as_bool),
            Some(true),
            "exact ID lookup must report exact=true at {target_distractors} distractors"
        );
        assert_eq!(
            first_recalled_id(&by_id),
            Some(id_t.as_str()),
            "exact ID must resolve T as #1 at {target_distractors} distractors"
        );
        assert!(
            first_recalled_content(&by_id).is_some_and(|c| c.starts_with(target_content)),
            "exact ID must preserve T content at {target_distractors} distractors"
        );

        // 2. Exact case-sensitive tag ALWAYS resolves T as #1.
        let by_tag = recall_handle(&storage, &cognitive, &output_config, target_tag)
            .await
            .expect("recall by exact tag");
        let tag_nodes = by_tag
            .get("nodes")
            .and_then(Value::as_array)
            .expect("nodes array for exact tag");
        assert_eq!(
            tag_nodes.len(),
            1,
            "exact tag must return solely T at {target_distractors} distractors"
        );
        assert_eq!(
            first_recalled_id(&by_tag),
            Some(id_t.as_str()),
            "exact tag must resolve T as #1 at {target_distractors} distractors"
        );

        // 3. Wrong-case tag MUST NOT fuzzy-match.
        let by_wrong_case = recall_handle(&storage, &cognitive, &output_config, wrong_case_tag)
            .await
            .expect("wrong-case recall returns structured refusal");
        assert_eq!(
            by_wrong_case.get("error").and_then(Value::as_str),
            Some("handle_required"),
            "wrong-case tag {wrong_case_tag} must not fuzzy-match at {target_distractors} distractors: {by_wrong_case}"
        );
        assert!(
            by_wrong_case.get("nodes").is_none(),
            "wrong-case tag must return zero nodes"
        );

        // 4. 8+ char unique prefix resolves T as #1 when unique, and fails closed as
        //    `ambiguous` (never silently picking a distractor) if sequential IDs share `&id_t[..12]`.
        if target_distractors == 0 {
            let by_prefix12 = recall_handle(&storage, &cognitive, &output_config, &prefix_12)
                .await
                .expect("recall by 12-char unique prefix at 0 distractors");
            assert_eq!(
                first_recalled_id(&by_prefix12),
                Some(id_t.as_str()),
                "12-char unique prefix `{prefix_12}` must resolve T as #1"
            );
        } else if let Some(unique_prefix) = shortest_unique_prefix(&id_t, &all_ids) {
            let by_unique = recall_handle(&storage, &cognitive, &output_config, &unique_prefix)
                .await
                .expect("recall by unique prefix");
            assert_eq!(
                first_recalled_id(&by_unique),
                Some(id_t.as_str()),
                "unique prefix `{unique_prefix}` must resolve T as #1"
            );
        } else {
            let by_shared = recall_handle(&storage, &cognitive, &output_config, &prefix_12)
                .await
                .expect("shared prefix recall returns structured ambiguity");
            assert_eq!(
                by_shared.get("error").and_then(Value::as_str),
                Some("ambiguous"),
                "shared 12-char prefix `{prefix_12}` must fail closed as ambiguous at {target_distractors} distractors: {by_shared}"
            );
        }
    }

    // Also prove a unique 8+ char strict prefix resolves #1 amidst 30+ distractors
    // by advancing into a fresh 16-seq hex bucket (at most 4 saves).
    let mut bucket_probe: Option<(String, String)> = None;
    for extra in 0..8usize {
        let probe_tag = format!("meta:prefix-probe-{extra}");
        let probe_id = save_fact(
            &storage,
            &cognitive,
            &format!("Prefix monotonicity probe #{extra} amidst 30+ distractors."),
            &[&probe_tag],
        )
        .await
        .expect("save prefix probe");
        all_ids.push(probe_id.clone());
        if let Some(pfx) = shortest_unique_prefix(&probe_id, &all_ids) {
            bucket_probe = Some((probe_id, pfx));
            break;
        }
    }
    let (probe_id, probe_prefix) =
        bucket_probe.expect("expected a unique >=8-char prefix amidst 30+ distractors");
    assert!(
        probe_prefix.len() >= 8 && probe_prefix.len() < probe_id.len(),
        "probe prefix `{probe_prefix}` must be a strict >=8-char prefix of `{probe_id}`"
    );
    let resolved_probe = recall_handle(&storage, &cognitive, &output_config, &probe_prefix)
        .await
        .expect("recall unique prefix amidst 30+ distractors");
    assert_eq!(
        first_recalled_id(&resolved_probe),
        Some(probe_id.as_str()),
        "unique prefix `{probe_prefix}` must resolve exact probe node as #1 amidst 30+ distractors"
    );
}

#[tokio::test]
async fn distractor_permutation_invariance_holds_across_isolated_stores() {
    let target_tag = "meta:perm-anchor-v72";
    let cohort_tag = "meta:perm-cohort-v72";
    let target_content =
        "Permutation-invariant target fact anchored to exact handle meta:perm-anchor-v72.";

    let mut records: Vec<(String, Vec<&'static str>)> = Vec::with_capacity(15);
    records.push((target_content.to_string(), vec![target_tag, cohort_tag]));
    records.push((
        "Cohort companion memory alpha carrying shared exact tag.".to_string(),
        vec![cohort_tag],
    ));
    records.push((
        "Cohort companion memory beta carrying shared exact tag.".to_string(),
        vec![cohort_tag],
    ));
    for idx in 0..12usize {
        records.push((
            format!("Unrelated distractor payload #{idx} for permutation invariance check."),
            vec!["distractor:perm-noise"],
        ));
    }

    let forward_order: Vec<usize> = (0..records.len()).collect();
    let reversed_order: Vec<usize> = (0..records.len()).rev().collect();
    // gcd(7, 15) == 1 guarantees a bijective permutation over all 15 records.
    let interleaved_order: Vec<usize> = (0..records.len())
        .map(|i| (i * 7 + 4) % records.len())
        .collect();
    assert_eq!(
        interleaved_order
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .len(),
        records.len(),
        "interleaved_order must be a bijection over all records"
    );

    let mut target_contents = Vec::with_capacity(3);
    let mut target_tag_sets = Vec::with_capacity(3);
    let mut cohort_content_sets = Vec::with_capacity(3);

    for order in [&forward_order, &reversed_order, &interleaved_order] {
        let dir = tempdir().expect("isolated permutation tempdir");
        let storage = vestige_mcp::strata_memory::open(dir.path()).expect("open isolated Strata");
        let cognitive = Arc::new(Mutex::new(CognitiveEngine::new()));
        let output_config = OutputConfig::default();

        let mut target_id = None;
        for &idx in order {
            let (content, tags) = records.get(idx).expect("valid record index");
            let id = save_fact(&storage, &cognitive, content, tags)
                .await
                .expect("save record in permuted order");
            if tags.contains(&target_tag) {
                target_id = Some(id);
            }
        }
        let id_t = target_id.expect("target record must be inserted");

        let by_tag = recall_handle(&storage, &cognitive, &output_config, target_tag)
            .await
            .expect("recall by exact tag");
        let by_id = recall_handle(&storage, &cognitive, &output_config, &id_t)
            .await
            .expect("recall by exact id");

        assert_eq!(
            first_recalled_id(&by_tag),
            Some(id_t.as_str()),
            "exact tag must resolve target id"
        );
        assert_eq!(
            first_recalled_content(&by_tag),
            first_recalled_content(&by_id),
            "exact tag and exact id must yield identical content"
        );

        let content_str = first_recalled_content(&by_tag)
            .expect("recalled target content")
            .to_string();
        let mut tags_vec: Vec<String> = by_tag
            .get("nodes")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|node| node.get("tags"))
            .and_then(Value::as_array)
            .map_or_default(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            });
        tags_vec.sort();
        target_contents.push(content_str);
        target_tag_sets.push(tags_vec);

        let cohort = recall_handle(&storage, &cognitive, &output_config, cohort_tag)
            .await
            .expect("recall shared exact cohort tag");
        let cohort_nodes = cohort
            .get("nodes")
            .and_then(Value::as_array)
            .expect("cohort nodes array");
        assert_eq!(
            cohort_nodes.len(),
            3,
            "shared exact tag must return exactly the 3 cohort members without distractors"
        );
        let cohort_set: BTreeSet<String> = cohort_nodes
            .iter()
            .filter_map(|n| n.get("content").and_then(Value::as_str).map(str::to_string))
            .collect();
        cohort_content_sets.push(cohort_set);
    }

    assert_eq!(target_contents.first(), target_contents.get(1));
    assert_eq!(target_contents.first(), target_contents.get(2));
    assert!(
        target_contents
            .first()
            .is_some_and(|c| c.starts_with(target_content))
    );
    assert_eq!(target_tag_sets.first(), target_tag_sets.get(1));
    assert_eq!(target_tag_sets.first(), target_tag_sets.get(2));
    assert_eq!(cohort_content_sets.first(), cohort_content_sets.get(1));
    assert_eq!(cohort_content_sets.first(), cohort_content_sets.get(2));
}
