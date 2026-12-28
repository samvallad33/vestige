use super::*;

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

pub(super) fn algo_name(v: u32) -> &'static str {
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

pub(super) fn hex_prefix(bytes: &[u8; 32], chars: usize) -> String {
    blake3::Hash::from_bytes(*bytes)
        .to_hex()
        .chars()
        .take(chars)
        .collect()
}
