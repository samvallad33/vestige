use super::{
    CHANGE_RECORD_BONUS, CausalCause, CausalWalkOptions, CausalWalkResult, DateTime, HashMap,
    HashSet, IdentifierTier, MAX_HOPS, NeedsReport, PathHop, REQUIRED_START_POINTS, ResolvedRange,
    Seed, StartAnchors, StartPoint, Utc, WalkContext, WalkRecord, WalkRejection, add_seed,
    age_days_before, normalize_start_points, normalized_anchors, normalized_tier, path_matches,
};

impl CausalWalkOptions {
    pub fn walk(
        &self,
        starts: &[StartPoint],
        records: &[WalkRecord],
        ctx: &WalkContext,
    ) -> CausalWalkResult {
        let normalized = normalize_start_points(starts);
        let starts = normalized.as_slice();
        let now = if ctx.now.timestamp() == 0 {
            Utc::now()
        } else {
            ctx.now
        };
        let mut missing: Vec<String> = Vec::new();

        if starts.is_empty() {
            return CausalWalkResult {
                causes: Vec::new(),
                needs_report: Some(NeedsReport {
                    missing: vec![
                        "no start point given; causal_walk never guesses a failure origin"
                            .to_string(),
                    ],
                    required_start_points: REQUIRED_START_POINTS
                        .iter()
                        .copied()
                        .map(str::to_string)
                        .collect(),
                }),
                rejected: Vec::new(),
            };
        }
        if ctx.multiple_repos {
            missing.push(
                "single repo per call: multiple version_range start points name different repos"
                    .to_string(),
            );
        }

        let by_id: HashMap<&str, &WalkRecord> =
            records.iter().map(|r| (r.id.as_str(), r)).collect();
        let mut anchors: Vec<Option<StartAnchors>> = Vec::with_capacity(starts.len());
        for start in starts {
            let mut a = StartAnchors::default();
            match start {
                StartPoint::FailingTest { name, .. } => {
                    let name_anchors = normalized_anchors(name);
                    if name_anchors.is_empty() {
                        missing.push(format!(
                            "failing test '{name}' is not identifier-shaped; give the test's exact name"
                        ));
                    } else {
                        a.entities.extend(name_anchors.iter().cloned());
                    }
                    for r in records {
                        let lower = r.content.to_lowercase();
                        if name_anchors.iter().any(|n| lower.contains(n)) {
                            a.entities.extend(r.entities.iter().cloned());
                            a.record_ids.insert(r.id.clone());
                            a.time = a.time.max(Some(r.created_at));
                        }
                    }
                    if a.record_ids.is_empty() && !name_anchors.is_empty() {
                        missing.push(format!(
                            "no record in scope names failing test '{name}' — ingest the failing run's note or its test-file commits"
                        ));
                    }
                }
                StartPoint::StackFrame { frame, .. } => {
                    let file = frame.split(':').next().unwrap_or(frame).trim();
                    let file_anchors = normalized_anchors(file);
                    if file_anchors.is_empty() {
                        missing.push(format!(
                            "stack frame '{frame}' names no identifier-shaped file"
                        ));
                    } else {
                        a.entities.extend(file_anchors.iter().cloned());
                    }
                    for r in records {
                        if file_anchors.iter().any(|f| r.entities.contains(f)) {
                            a.time = a.time.max(Some(r.created_at));
                        }
                    }
                }
                StartPoint::CiRun { run_id, .. } => match ctx.runs.get(run_id) {
                    None => missing.push(format!(
                        "no agent trace for run '{run_id}' — the run recorded no events"
                    )),
                    Some(ev) => {
                        a.entities.extend(ev.entities.iter().cloned());
                        for id in &ev.referenced_ids {
                            if let Some(r) = by_id.get(id.as_str()) {
                                a.entities.extend(r.entities.iter().cloned());
                                a.record_ids.insert(r.id.clone());
                                a.time = a.time.max(Some(r.created_at));
                            }
                        }
                        if let Some(t) = ev.last_event_at.and_then(DateTime::from_timestamp_millis)
                        {
                            a.time = a.time.max(Some(t));
                        }
                    }
                },
                StartPoint::LoggedWrite { node_id } => match by_id.get(node_id.as_str()) {
                    None => {
                        missing.push(format!("logged write '{node_id}' not found in this scope"));
                    }
                    Some(r) => {
                        a.entities.extend(r.entities.iter().cloned());
                        a.record_ids.insert(r.id.clone());
                        a.time = Some(r.created_at);
                    }
                },
                StartPoint::VersionRange { .. } => {}
            }
            anchors.push((!a.entities.is_empty() || !a.record_ids.is_empty()).then_some(a));
        }

        let failure_time = anchors
            .iter()
            .flatten()
            .filter_map(|a| a.time)
            .max()
            .unwrap_or(now);
        let anchor_pool: HashSet<&str> = anchors
            .iter()
            .flatten()
            .flat_map(|a| a.entities.iter().map(String::as_str))
            .collect();
        let anchor_record_ids: HashSet<&str> = anchors
            .iter()
            .flatten()
            .flat_map(|a| a.record_ids.iter().map(String::as_str))
            .collect();

        let mut seeds: HashMap<&str, Seed> = HashMap::new();
        let mut rejections: Vec<WalkRejection> = Vec::new();

        for (idx, start) in starts.iter().enumerate() {
            match start {
                StartPoint::FailingTest { name, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    if a.record_ids.is_empty() {
                        continue;
                    }
                    let name_anchors = normalized_anchors(name);
                    let test_files: Vec<&String> = a
                        .entities
                        .iter()
                        .filter(|e| normalized_tier(e) == IdentifierTier::Path)
                        .collect();
                    if test_files.is_empty() {
                        missing.push(format!(
                            "records naming failing test '{name}' carry no file path — ingest the failing run's note or its test-file commits"
                        ));
                        continue;
                    }
                    for r in records {
                        if anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let touched: Vec<&String> = test_files
                            .iter()
                            .filter(|f| r.files.iter().any(|rf| path_matches(rf, f)))
                            .copied()
                            .collect();
                        if r.is_commit {
                            if let Some(&first_touched) = touched.first() {
                                let others: Vec<&str> = r
                                    .files
                                    .iter()
                                    .filter(|f| !test_files.iter().any(|t| path_matches(f, t)))
                                    .map(String::as_str)
                                    .collect();
                                let others_s = if others.is_empty() {
                                    "no other file".to_string()
                                } else {
                                    others.join(", ")
                                };
                                add_seed(
                                    &mut seeds,
                                    r,
                                    touched.into_iter().cloned().collect(),
                                    PathHop {
                                        via: "failing_test/co_touch".into(),
                                        hop: format!("{first_touched} -> {others_s}"),
                                    },
                                    false,
                                );
                            }
                        } else if test_files.iter().any(|f| r.entities.contains(f))
                            || name_anchors.iter().any(|n| r.entities.contains(n))
                        {
                            let joined_files = test_files
                                .iter()
                                .map(|f| f.as_str())
                                .collect::<Vec<_>>()
                                .join(", ");
                            rejections.push(WalkRejection {
                                id: r.id.clone(),
                                reason: format!(
                                    "report about the change, not a commit co-touching the test file(s) {joined_files}"
                                ),
                                shared_anchors: r
                                    .entities
                                    .iter()
                                    .filter(|e| anchor_pool.contains(e.as_str()))
                                    .count(),
                            });
                        }
                    }
                }
                StartPoint::StackFrame { frame, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    let file = frame.split(':').next().unwrap_or(frame).trim();
                    let file_anchor = a.entities.iter().next().cloned().unwrap_or_default();
                    let mut touchers: Vec<&WalkRecord> = records
                        .iter()
                        .filter(|r| {
                            r.is_commit
                                && (r.files.iter().any(|f| path_matches(f, file))
                                    || r.symbols.iter().any(|s| {
                                        s.rsplit_once('/')
                                            .is_some_and(|(p, _)| path_matches(p, file))
                                    }))
                        })
                        .collect();
                    touchers.sort_by_key(|r| r.created_at);
                    if touchers.is_empty() {
                        missing.push(format!(
                            "no commit record's hunk spans cover '{file}' — ingest git history (`vestige ingest-git <repo>`)"
                        ));
                        continue;
                    }
                    let Some(&prime) = touchers.iter().rev().find(|r| r.created_at <= failure_time)
                    else {
                        missing.push(format!(
                            "every commit touching '{file}' postdates the failure anchor; nothing pre-failure to blame"
                        ));
                        continue;
                    };
                    add_seed(
                        &mut seeds,
                        prime,
                        vec![file_anchor],
                        PathHop {
                            via: "stack_frame/last_toucher".into(),
                            hop: frame.clone(),
                        },
                        false,
                    );
                    for earlier in touchers
                        .into_iter()
                        .filter(|e| e.created_at < prime.created_at)
                    {
                        rejections.push(WalkRejection {
                            id: earlier.id.clone(),
                            reason: format!(
                                "earlier toucher of {file}; the last pre-failure toucher is the prime suspect (SZZ-lite)"
                            ),
                            shared_anchors: earlier
                                .entities
                                .iter()
                                .filter(|e| anchor_pool.contains(e.as_str()))
                                .count(),
                        });
                    }
                }
                StartPoint::CiRun { run_id, .. } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    for r in records {
                        if anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let shared: Vec<String> = r
                            .entities
                            .iter()
                            .filter(|e| a.entities.contains(*e))
                            .cloned()
                            .collect();
                        if let Some(hop_anchor) = shared.first().cloned() {
                            add_seed(
                                &mut seeds,
                                r,
                                shared,
                                PathHop {
                                    via: "ci_run/failed_calls".into(),
                                    hop: format!("run {run_id} via {hop_anchor}"),
                                },
                                false,
                            );
                        }
                    }
                }
                StartPoint::LoggedWrite { node_id } => {
                    let Some(Some(a)) = anchors.get(idx) else {
                        continue;
                    };
                    let neighbours = ctx.edges.get(node_id);
                    for r in records {
                        if r.id == *node_id || anchor_record_ids.contains(r.id.as_str()) {
                            continue;
                        }
                        let shared: Vec<String> = r
                            .entities
                            .iter()
                            .filter(|e| a.entities.contains(*e))
                            .cloned()
                            .collect();
                        if neighbours.is_some_and(|ns| ns.iter().any(|n| n == &r.id)) {
                            add_seed(
                                &mut seeds,
                                r,
                                shared.clone(),
                                PathHop {
                                    via: "logged_write/edge".into(),
                                    hop: format!("edge {node_id} -> {}", r.id),
                                },
                                true,
                            );
                        }
                        if let Some(hop_anchor) = shared.first().cloned() {
                            add_seed(
                                &mut seeds,
                                r,
                                shared,
                                PathHop {
                                    via: "logged_write/shared_anchor".into(),
                                    hop: hop_anchor,
                                },
                                false,
                            );
                        }
                    }
                }
                StartPoint::VersionRange {
                    worked_in,
                    broke_in,
                    ..
                } => match ctx.ranges.get(&idx) {
                    Some(Err(msg)) => missing.push(msg.clone()),
                    Some(Ok(range)) => {
                        for r in records.iter().filter(|r| {
                            r.is_commit && r.sha.as_ref().is_some_and(|s| range.shas.contains(s))
                        }) {
                            let overlapping: Vec<String> = r
                                .entities
                                .iter()
                                .filter(|e| anchor_pool.contains(e.as_str()))
                                .cloned()
                                .collect();
                            if let Some(hop_anchor) = overlapping.first().cloned() {
                                add_seed(
                                    &mut seeds,
                                    r,
                                    overlapping,
                                    PathHop {
                                        via: "version_range/rev_list".into(),
                                        hop: format!(
                                            "{worked_in}..{broke_in} ({}) via {hop_anchor}",
                                            range.shas.len()
                                        ),
                                    },
                                    false,
                                );
                            }
                        }
                    }
                    None => {}
                },
            }
        }

        let active_ranges: Vec<&ResolvedRange> = ctx
            .ranges
            .values()
            .filter_map(|r| r.as_ref().ok())
            .collect();
        let lookback_days_f64 = f64::from(
            i32::try_from(self.lookback_days.clamp(0, i64::from(i32::MAX))).unwrap_or(i32::MAX),
        );

        let mut candidates: Vec<(&WalkRecord, Seed)> = Vec::new();
        for (id, s) in &seeds {
            let Some(&r) = by_id.get(id) else { continue };
            let age_days = age_days_before(failure_time, r.created_at);
            let shared_n = s.anchors.len();
            if age_days <= 0.0 {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: "record is newer than the failure anchor".into(),
                    shared_anchors: shared_n,
                });
                continue;
            }
            if age_days > lookback_days_f64 {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: format!("outside the {}d lookback window", self.lookback_days),
                    shared_anchors: shared_n,
                });
                continue;
            }
            if shared_n == 0 && !s.via_edge {
                rejections.push(WalkRejection {
                    id: r.id.clone(),
                    reason: "shares no anchor with the start points".into(),
                    shared_anchors: 0,
                });
                continue;
            }
            if !active_ranges.is_empty() && r.is_commit {
                let in_any = r
                    .sha
                    .as_ref()
                    .is_some_and(|sha| active_ranges.iter().any(|rg| rg.shas.contains(sha)));
                if !in_any {
                    if let Some(first_range) = active_ranges.first() {
                        rejections.push(WalkRejection {
                            id: r.id.clone(),
                            reason: format!(
                                "outside version range {}..{}",
                                first_range.worked_in, first_range.broke_in
                            ),
                            shared_anchors: shared_n,
                        });
                    }
                    continue;
                }
            }
            candidates.push((r, s.clone()));
        }

        let n_f = f64::from(u32::try_from(candidates.len()).unwrap_or(u32::MAX));
        let mut df: HashMap<&str, usize> = HashMap::new();
        for (_, s) in &candidates {
            for a in &s.anchors {
                *df.entry(a.as_str()).or_default() += 1;
            }
        }
        let idf = |e: &str| -> f64 {
            let d = f64::from(u32::try_from(df.get(e).copied().unwrap_or(0)).unwrap_or(u32::MAX));
            ((1.0 + n_f) / (1.0 + d)).ln().max(0.0) * normalized_tier(e).weight()
        };

        let evidence_targets: Vec<String> = anchor_record_ids
            .iter()
            .copied()
            .map(str::to_string)
            .collect();

        let mut causes: Vec<CausalCause> = candidates
            .iter()
            .map(|(r, s)| {
                let age_days = age_days_before(failure_time, r.created_at);
                let entity_term: f64 = s.anchors.iter().map(|a| idf(a)).sum();
                let recency_term = 0.3 * (1.0 / (1.0 + age_days / lookback_days_f64));
                let change_term = if r.is_commit {
                    CHANGE_RECORD_BONUS
                } else {
                    0.0
                };
                let mut anchors_sorted: Vec<String> = s.anchors.iter().cloned().collect();
                anchors_sorted.sort_by(|a, b| idf(b).total_cmp(&idf(a)));
                CausalCause {
                    id: r.id.clone(),
                    sha: r.sha.clone(),
                    score: entity_term + recency_term + change_term,
                    path: s.hops.iter().take(MAX_HOPS).cloned().collect(),
                    shared_anchors: anchors_sorted,
                    evidence_to: evidence_targets.clone(),
                }
            })
            .collect();

        causes.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then(
                    by_id
                        .get(b.id.as_str())
                        .is_some_and(|r| r.is_commit)
                        .cmp(&by_id.get(a.id.as_str()).is_some_and(|r| r.is_commit)),
                )
                .then(
                    by_id
                        .get(a.id.as_str())
                        .map_or(failure_time, |r| r.created_at)
                        .cmp(
                            &by_id
                                .get(b.id.as_str())
                                .map_or(failure_time, |r| r.created_at),
                        ),
                )
        });
        causes.truncate(self.max_causes);

        rejections.sort_by(|a, b| {
            b.shared_anchors
                .cmp(&a.shared_anchors)
                .then(a.reason.cmp(&b.reason))
        });
        rejections.truncate(self.max_rejections);

        let needs_report = if causes.is_empty() {
            let mut required: Vec<String> = if starts
                .iter()
                .all(|s| matches!(s, StartPoint::VersionRange { .. }))
            {
                REQUIRED_START_POINTS
                    .get(..4)
                    .unwrap_or(REQUIRED_START_POINTS)
                    .iter()
                    .copied()
                    .map(str::to_string)
                    .collect()
            } else {
                starts
                    .iter()
                    .map(|s| {
                        format!(
                            "an anchor for {} (a record that resolves it in this scope)",
                            s.label()
                        )
                    })
                    .collect()
            };
            required.sort();
            required.dedup();
            if missing.is_empty() {
                missing.push(
                    "the start points anchored no candidate records in the lookback window".into(),
                );
            }
            Some(NeedsReport {
                missing,
                required_start_points: required,
            })
        } else {
            None
        };

        CausalWalkResult {
            causes,
            needs_report,
            rejected: rejections,
        }
    }
}
