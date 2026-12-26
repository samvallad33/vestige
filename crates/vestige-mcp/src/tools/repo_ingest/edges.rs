use super::{
    Duration, EdgeCtx, EdgeStats, GitCommit, HashMap, HashSet, Instant, Stats, commit_is_newer,
    commit_patch_id, commit_symbol_handles, file_anchor_id, git_records, hunk_anchor_id,
    lock_bumps_with_context, note_edge, note_known_commit_edge, upstream_range,
};

pub(super) fn record_git_edges(
    ctx: &EdgeCtx<'_>,
    commits: &[GitCommit],
    started: Instant,
    budget: Duration,
    stats: &mut Stats,
) -> EdgeStats {
    let mut out = EdgeStats::default();
    let known: HashSet<&str> = commits
        .iter()
        .map(|commit| commit.sha.as_str())
        .chain(ctx.sha_to_id.keys().map(String::as_str))
        .collect();
    for commit in commits {
        if !ctx.dry_run && started.elapsed() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        let source = ctx.sha_to_id.get(&commit.sha);
        if source.is_none() && !ctx.dry_run {
            continue;
        }
        for file in &commit.files {
            note_edge(
                ctx.storage,
                source,
                &file_anchor_id(file),
                "touched",
                ctx.dry_run,
                &mut out.touched,
            );
        }
        for hunk in &commit.hunks {
            note_edge(
                ctx.storage,
                source,
                &hunk_anchor_id(&hunk.file, hunk.start, hunk.len),
                "touched",
                ctx.dry_run,
                &mut out.touched,
            );
        }
        for sym_handle in commit_symbol_handles(commit, ctx.root) {
            note_edge(
                ctx.storage,
                source,
                &sym_handle,
                "touched",
                ctx.dry_run,
                &mut out.symbols,
            );
        }
        for parent in &commit.parents {
            note_known_commit_edge(
                ctx,
                &known,
                source,
                parent,
                "derived_from",
                &mut out.parents,
            );
        }
        if let Some(reverted) = &commit.reverts {
            note_known_commit_edge(ctx, &known, source, reverted, "corrects", &mut out.reverts);
        }
        if let Some(original) = &commit.cherry_picked_from {
            note_known_commit_edge(
                ctx,
                &known,
                source,
                original,
                "derived_from",
                &mut out.cherry_picks,
            );
        }
        for fixed in &commit.fixes {
            note_known_commit_edge(ctx, &known, source, fixed, "corrects", &mut out.fixes);
        }
        for bump in &lock_bumps_with_context(ctx.root, commit) {
            if !ctx.dry_run && started.elapsed() >= budget {
                stats.stopped_by_budget = true;
                break;
            }
            let new_id =
                git_records::package_anchor_id(&bump.ecosystem, &bump.package, &bump.new_version);
            let old_id =
                git_records::package_anchor_id(&bump.ecosystem, &bump.package, &bump.old_version);
            note_edge(
                ctx.storage,
                source,
                &new_id,
                "touched",
                ctx.dry_run,
                &mut out.packages,
            );
            note_edge(
                ctx.storage,
                source,
                &old_id,
                "supersedes",
                ctx.dry_run,
                &mut out.packages,
            );
            if let Some(range) = upstream_range(ctx.root, commit, bump) {
                note_edge(
                    ctx.storage,
                    source,
                    &range,
                    "anchored_to",
                    ctx.dry_run,
                    &mut out.upstream,
                );
            }
        }
    }
    record_patch_identities(ctx, commits, &known, started, budget, stats, &mut out);
    out
}

pub(super) struct PatchFacts {
    pub(super) index: usize,
    pub(super) forward: String,
    pub(super) reverse: String,
}

pub(super) fn record_patch_identities(
    ctx: &EdgeCtx<'_>,
    commits: &[GitCommit],
    known: &HashSet<&str>,
    started: Instant,
    budget: Duration,
    stats: &mut Stats,
    out: &mut EdgeStats,
) {
    let mut facts: Vec<PatchFacts> = Vec::new();
    for (index, commit) in commits.iter().enumerate() {
        if !ctx.dry_run && started.elapsed() >= budget {
            stats.stopped_by_budget = true;
            break;
        }
        if commit.parents.len() != 1 || commit.files.is_empty() {
            continue;
        }
        let Some(parent) = commit.parents.first() else {
            continue;
        };
        let (Some(forward), Some(reverse)) = (
            commit_patch_id(ctx.root, parent, &commit.sha),
            commit_patch_id(ctx.root, &commit.sha, parent),
        ) else {
            continue;
        };
        facts.push(PatchFacts {
            index,
            forward,
            reverse,
        });
    }
    for fact in &facts {
        let Some(commit) = commits.get(fact.index) else {
            continue;
        };
        if commit.reverts.is_some() {
            continue;
        }
        let source = ctx.sha_to_id.get(&commit.sha);
        if source.is_none() && !ctx.dry_run {
            continue;
        }
        for other in &facts {
            if other.index != fact.index
                && other.forward == fact.reverse
                && commit_is_newer(commits, fact.index, other.index)
                && let Some(older) = commits.get(other.index)
            {
                note_known_commit_edge(
                    ctx,
                    known,
                    source,
                    &older.sha,
                    "corrects",
                    &mut out.patch_ids,
                );
            }
        }
    }
    let mut groups: HashMap<String, Vec<usize>> = HashMap::new();
    for fact in &facts {
        groups
            .entry(fact.forward.clone())
            .or_default()
            .push(fact.index);
    }
    for group in groups.values() {
        if group.len() < 2 {
            continue;
        }
        let Some(oldest) = group.iter().copied().min_by(|&left, &right| {
            if commit_is_newer(commits, left, right) {
                std::cmp::Ordering::Greater
            } else if commit_is_newer(commits, right, left) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        }) else {
            continue;
        };
        let Some(older) = commits.get(oldest) else {
            continue;
        };
        for &index in group {
            if index != oldest
                && commit_is_newer(commits, index, oldest)
                && let Some(commit) = commits.get(index)
            {
                let source = ctx.sha_to_id.get(&commit.sha);
                if source.is_some() || ctx.dry_run {
                    note_known_commit_edge(
                        ctx,
                        known,
                        source,
                        &older.sha,
                        "derived_from",
                        &mut out.patch_ids,
                    );
                }
            }
        }
    }
}
