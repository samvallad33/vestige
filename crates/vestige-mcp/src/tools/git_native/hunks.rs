use super::*;

// ============================================================================
// 5. PURE IN-MEMORY BYTE-SLICE HUNK PATCHING (ZERO `git apply` SUBPROCESS)
// ============================================================================

/// Parsed unified diff hunk ready for pure in-memory forward or reverse patching.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHunk {
    pub old_start: usize,
    pub old_count: usize,
    pub new_start: usize,
    pub new_count: usize,
    pub lines: Vec<HunkLine>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HunkLine {
    Context(String),
    Added(String),
    Removed(String),
}

/// Parse a unified diff patch string into structured hunks.
pub fn parse_unified_hunks(patch: &str) -> Result<Vec<ParsedHunk>, String> {
    let mut out = Vec::new();
    let mut cur: Option<ParsedHunk> = None;

    for raw in patch.lines() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some(rest) = line.strip_prefix("@@ ") {
            if let Some(h) = cur.take() {
                out.push(h);
            }
            let header_body = rest.split_once(" @@").map_or(rest, |(head, _)| head).trim();
            let mut parts = header_body.split_whitespace();
            let old_spec = parts
                .next()
                .and_then(|s| s.strip_prefix('-'))
                .ok_or_else(|| format!("malformed hunk header: {line}"))?;
            let new_spec = parts
                .next()
                .and_then(|s| s.strip_prefix('+'))
                .ok_or_else(|| format!("malformed hunk header: {line}"))?;
            let (old_start, old_count) = parse_range_spec(old_spec)?;
            let (new_start, new_count) = parse_range_spec(new_spec)?;
            cur = Some(ParsedHunk {
                old_start,
                old_count,
                new_start,
                new_count,
                lines: Vec::new(),
            });
            continue;
        }
        if let Some(hunk) = cur.as_mut() {
            if let Some(body) = line.strip_prefix(' ') {
                hunk.lines.push(HunkLine::Context(body.to_string()));
            } else if let Some(body) = line.strip_prefix('+') {
                hunk.lines.push(HunkLine::Added(body.to_string()));
            } else if let Some(body) = line.strip_prefix('-') {
                hunk.lines.push(HunkLine::Removed(body.to_string()));
            } else if line.starts_with("\\ No newline at end of file") {
                // Ignore trailing-newline marker cleanly.
            }
        }
    }
    if let Some(h) = cur {
        out.push(h);
    }
    Ok(out)
}

pub(super) fn parse_range_spec(spec: &str) -> Result<(usize, usize), String> {
    match spec.split_once(',') {
        Some((s, c)) => Ok((
            s.parse::<usize>()
                .map_err(|_| format!("invalid hunk start '{s}'"))?,
            c.parse::<usize>()
                .map_err(|_| format!("invalid hunk count '{c}'"))?,
        )),
        None => Ok((
            spec.parse::<usize>()
                .map_err(|_| format!("invalid hunk start '{spec}'"))?,
            1,
        )),
    }
}

/// Apply one or more unified hunks purely in memory (forward when `reverse == false`,
/// reverse when `reverse == true`), returning the patched UTF-8 text without spawning `git apply`.
pub fn apply_hunks_in_memory(
    content: &str,
    hunks: &[ParsedHunk],
    reverse: bool,
) -> Result<String, String> {
    let had_trailing_nl = content.ends_with('\n');
    let src_lines: Vec<String> = content.lines().map(str::to_string).collect();
    let mut out: Vec<String> = Vec::with_capacity(src_lines.len());
    let mut cursor: usize = 0;

    let mut ordered: Vec<&ParsedHunk> = hunks.iter().collect();
    ordered.sort_by_key(|h| if reverse { h.new_start } else { h.old_start });

    for hunk in ordered {
        let target_start_1based = if reverse {
            hunk.new_start
        } else {
            hunk.old_start
        };
        let start_idx = target_start_1based.saturating_sub(1);
        if start_idx < cursor || start_idx > src_lines.len() {
            return Err(format!(
                "hunk start line {} out of bounds (cursor={cursor}, total={})",
                target_start_1based,
                src_lines.len()
            ));
        }
        if let Some(prefix) = src_lines.get(cursor..start_idx) {
            out.extend_from_slice(prefix);
        }
        let mut src_pos = start_idx;

        for hl in &hunk.lines {
            match (hl, reverse) {
                (HunkLine::Context(expected), _) => {
                    let actual = src_lines.get(src_pos).ok_or_else(|| {
                        "context line past EOF during in-memory patch".to_string()
                    })?;
                    if actual != expected {
                        return Err(format!(
                            "context mismatch at line {}: expected {expected:?}, got {actual:?}",
                            src_pos + 1
                        ));
                    }
                    out.push(actual.clone());
                    src_pos += 1;
                }
                (HunkLine::Removed(expected), false) | (HunkLine::Added(expected), true) => {
                    let actual = src_lines.get(src_pos).ok_or_else(|| {
                        "removed line past EOF during in-memory patch".to_string()
                    })?;
                    if actual != expected {
                        return Err(format!(
                            "line mismatch at line {}: expected {expected:?}, got {actual:?}",
                            src_pos + 1
                        ));
                    }
                    src_pos += 1;
                }
                (HunkLine::Added(inserted), false) | (HunkLine::Removed(inserted), true) => {
                    out.push(inserted.clone());
                }
            }
        }
        cursor = src_pos;
    }

    if let Some(tail) = src_lines.get(cursor..) {
        out.extend_from_slice(tail);
    }

    let mut rendered = out.join("\n");
    if had_trailing_nl && !rendered.is_empty() {
        rendered.push('\n');
    }
    Ok(rendered)
}

// ============================================================================
// 6. 2-STAGE DETERMINISTIC `ddmin` + `ProbDD` COUNTERFACTUAL MINIMIZER
// ============================================================================

/// Result of 2-stage deterministic `ddmin` + `ProbDD` minimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MinimizedSubset {
    /// 1-minimal subset of hunk indices whose presence causes the oracle to pass (fix property).
    pub minimal_indices: Vec<usize>,
    pub oracle_calls: usize,
    pub stage_used: String,
}

/// Two-stage deterministic counterfactual minimizer:
/// - `oracle(subset)` returns `Ok(true)` iff applying ONLY `subset` satisfies the target
///   property (e.g., fixes the failing test).
/// - Stage 1 (ProbDD — Wang et al. ESEC/FSE 2021 in deterministic Q16.16): assigns uniform
///   initial inclusion probabilities `p_i`, selects the prefix `R` of lowest-probability
///   candidates maximizing expected reduction `|R| * prod_{j in R} (1 - p_j)`, and tests
///   `current \ R`. On pass, deletes `R` in one jump; on fail, applies exact Bayesian
///   posterior update `p_j <- p_j / (1 - prod_{k in R} (1 - p_k))` (pinning singletons to `1.0`).
/// - Stage 2 (memoized `ddmin` check): guarantees strict 1-minimality with zero duplicate probes.
pub fn minimize_causal_hunks_ddmin_probdd<F>(
    hunk_count: usize,
    mut oracle: F,
) -> Result<MinimizedSubset, String>
where
    F: FnMut(&[usize]) -> Result<bool, String>,
{
    const Q16_ONE: u64 = 65_536;
    if hunk_count == 0 {
        return Ok(MinimizedSubset {
            minimal_indices: Vec::new(),
            oracle_calls: 0,
            stage_used: "empty".to_string(),
        });
    }

    let mut current: Vec<usize> = (0..hunk_count).collect();
    let mut memo: BTreeMap<Vec<usize>, bool> = BTreeMap::new();
    let mut calls: usize = 0;

    let mut probe = |subset: &[usize]| -> Result<bool, String> {
        let key = subset.to_vec();
        if let Some(&cached) = memo.get(&key) {
            return Ok(cached);
        }
        calls += 1;
        let res = oracle(&key)?;
        memo.insert(key, res);
        Ok(res)
    };

    // Stage 1: Deterministic Q16.16 ProbDD batch gain maximization (`p0 = 0.10 = 6554 / 65536`).
    let mut probs: BTreeMap<usize, u64> = current.iter().map(|&idx| (idx, 6_554u64)).collect();

    while current.len() >= 2 {
        let mut removable: Vec<(u64, usize)> = current
            .iter()
            .copied()
            .filter_map(|id| {
                let p = probs.get(&id).copied().unwrap_or(Q16_ONE);
                (p < Q16_ONE).then_some((p, id))
            })
            .collect();
        if removable.is_empty() {
            break;
        }
        removable.sort_unstable();

        // Pick prefix length `k` (1..=removable.len() - keep_at_least_1) maximizing
        // `gain(k) = k * prod_{j=0..k} (1 - p_j)` in deterministic Q16.16.
        let max_k = removable.len().min(current.len().saturating_sub(1));
        if max_k == 0 {
            break;
        }
        let mut best_k = 1usize;
        let mut best_gain: u128 = 0;
        let mut best_prod_q16: u64 = Q16_ONE;
        let mut running_prod_q16: u64 = Q16_ONE;

        for (i, &(p_q16, _)) in removable.iter().take(max_k).enumerate() {
            let one_minus_p = Q16_ONE.saturating_sub(p_q16);
            running_prod_q16 =
                u64::try_from((u128::from(running_prod_q16) * u128::from(one_minus_p)) >> 16)
                    .unwrap_or(0);
            let k = i + 1;
            let gain = (k as u128).saturating_mul(u128::from(running_prod_q16));
            if gain > best_gain {
                best_gain = gain;
                best_k = k;
                best_prod_q16 = running_prod_q16;
            }
        }

        let remove_ids: Vec<usize> = removable.iter().take(best_k).map(|&(_, id)| id).collect();
        let candidate: Vec<usize> = current
            .iter()
            .copied()
            .filter(|id| !remove_ids.contains(id))
            .collect();

        if probe(&candidate)? {
            current = candidate;
            for id in remove_ids {
                probs.remove(&id);
            }
        } else if remove_ids.len() == 1 {
            // Single element removal failed -> proven essential in current subset!
            if let Some(&only) = remove_ids.first() {
                probs.insert(only, Q16_ONE);
            }
        } else {
            // Exact Bayesian posterior update: `p_j <- min(1, p_j / (1 - prod(1 - p)))`.
            let denom_q16 = Q16_ONE.saturating_sub(best_prod_q16).max(1);
            for id in remove_ids {
                let p_old = probs.get(&id).copied().unwrap_or(Q16_ONE);
                let p_new = u64::try_from(
                    ((u128::from(p_old) << 16) / u128::from(denom_q16))
                        .min(u128::from(Q16_ONE - 1)),
                )
                .unwrap_or(Q16_ONE - 1);
                probs.insert(id, p_new.max(p_old.saturating_add(1)));
            }
        }
    }

    // Stage 2: Memoized 1-minimal ddmin verification (zero redundant calls).
    let mut changed = true;
    while changed && current.len() >= 2 {
        changed = false;
        for pos in 0..current.len() {
            let mut without = Vec::with_capacity(current.len() - 1);
            if let Some(left) = current.get(..pos) {
                without.extend_from_slice(left);
            }
            if let Some(right) = current.get(pos + 1..) {
                without.extend_from_slice(right);
            }
            if probe(&without)? {
                current = without;
                changed = true;
                break;
            }
        }
    }

    current.sort_unstable();
    Ok(MinimizedSubset {
        minimal_indices: current,
        oracle_calls: calls,
        stage_used: "probdd+ddmin".to_string(),
    })
}
