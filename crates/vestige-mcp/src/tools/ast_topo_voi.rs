//! Surgical def-use AST slicing with Hashline fold handles, 3-stage topological
//! graph compression (Transitive Reduction, degree-2 chain folding, Steiner backbone),
//! and closed-loop `Q16.16` velocity-form PID+AIMD VoI knapsack packing.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

const Q16_ONE: u64 = 65_536;

/// Output of structural def-use AST slicing accompanied by a deterministic Hashline handle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SlicedAstOutput {
    /// Target symbol requested for extraction.
    pub target_symbol: String,
    /// `(1-based_line_number, raw_line)` kept after def-use closure pruning.
    pub lines: Vec<(usize, String)>,
    /// Deterministic fold handle formatted `<start>..<end>#<HEX4>`.
    pub hashline_handle: String,
    /// Total non-empty lines in input source.
    pub original_lines: usize,
    /// Lines retained in the sliced output.
    pub kept_lines: usize,
}

#[derive(Clone, Debug)]
struct TopLevelItem {
    name: String,
    start_line: usize,
    end_line: usize,
    lines: Vec<(usize, String)>,
    idents: BTreeSet<String>,
}

fn extract_identifiers(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut cur = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            if cur
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            {
                out.insert(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if !cur.is_empty()
        && cur
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
    {
        out.insert(cur);
    }
    out
}

fn parse_top_level_decl_name(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
        return None;
    }
    let cleaned = trimmed
        .strip_prefix("pub(crate) ")
        .or_else(|| trimmed.strip_prefix("pub "))
        .unwrap_or(trimmed);
    let rest = cleaned
        .strip_prefix("async fn ")
        .or_else(|| cleaned.strip_prefix("fn "))
        .or_else(|| cleaned.strip_prefix("struct "))
        .or_else(|| cleaned.strip_prefix("enum "))
        .or_else(|| cleaned.strip_prefix("const "))
        .or_else(|| cleaned.strip_prefix("def "))
        .or_else(|| cleaned.strip_prefix("function "))?;
    let mut ident = String::new();
    for ch in rest.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            ident.push(ch);
        } else {
            break;
        }
    }
    if ident.is_empty() { None } else { Some(ident) }
}

/// Extracts `target_symbol` plus its transitive local def-use dependency closure,
/// computing a deterministic Hashline fold handle (`start..end#HEX4`).
pub fn slice_def_use_hashline(source: &str, target_symbol: &str) -> SlicedAstOutput {
    let raw_lines: Vec<&str> = source.lines().collect();
    let original_lines = raw_lines.iter().filter(|l| !l.trim().is_empty()).count();

    let mut items: Vec<TopLevelItem> = Vec::new();
    let mut idx = 0_usize;
    while idx < raw_lines.len() {
        let line_str = raw_lines.get(idx).copied().unwrap_or("");
        if let Some(name) = parse_top_level_decl_name(line_str) {
            let start_line = idx + 1;
            let mut block_lines = Vec::new();
            let mut depth: i32 = 0;
            let mut saw_brace = false;
            let mut cur = idx;
            while cur < raw_lines.len() {
                let text = raw_lines.get(cur).copied().unwrap_or("");
                block_lines.push((cur + 1, text.to_string()));
                for ch in text.chars() {
                    if ch == '{' {
                        depth += 1;
                        saw_brace = true;
                    } else if ch == '}' {
                        depth -= 1;
                    }
                }
                if saw_brace && depth <= 0 {
                    break;
                }
                if !saw_brace && text.trim_end().ends_with(';') {
                    break;
                }
                cur += 1;
            }
            let end_line = cur + 1;
            let mut idents = BTreeSet::new();
            for (_, text) in &block_lines {
                idents.extend(extract_identifiers(text));
            }
            items.push(TopLevelItem {
                name,
                start_line,
                end_line,
                lines: block_lines,
                idents,
            });
            idx = cur + 1;
            continue;
        }
        idx += 1;
    }

    let mut name_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, item) in items.iter().enumerate() {
        name_to_idx.entry(item.name.clone()).or_insert(i);
    }

    let mut kept_indices: BTreeSet<usize> = BTreeSet::new();
    if let Some(&root_idx) = name_to_idx.get(target_symbol) {
        let mut queue = VecDeque::new();
        kept_indices.insert(root_idx);
        queue.push_back(root_idx);
        while let Some(cur_idx) = queue.pop_front() {
            let Some(item) = items.get(cur_idx) else {
                continue;
            };
            for sym in &item.idents {
                if let Some(&dep_idx) = name_to_idx.get(sym)
                    && kept_indices.insert(dep_idx)
                {
                    queue.push_back(dep_idx);
                }
            }
        }
    }

    let mut lines: Vec<(usize, String)> = Vec::new();
    let mut min_line = usize::MAX;
    let mut max_line = 0_usize;
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:hashline:v1");
    for idx_kept in kept_indices {
        if let Some(item) = items.get(idx_kept) {
            min_line = min_line.min(item.start_line);
            max_line = max_line.max(item.end_line);
            for (ln, text) in &item.lines {
                hasher.update(&(*ln as u64).to_le_bytes());
                hasher.update(text.as_bytes());
                lines.push((*ln, text.clone()));
            }
        }
    }

    if min_line == usize::MAX {
        min_line = 0;
    }
    let digest = hasher.finalize();
    let bytes = digest.as_bytes();
    let b0 = bytes.first().copied().unwrap_or(0);
    let b1 = bytes.get(1).copied().unwrap_or(0);
    let hashline_handle = format!("{min_line}..{max_line}#{b0:02X}{b1:02X}");
    let kept_lines = lines.iter().filter(|(_, l)| !l.trim().is_empty()).count();

    SlicedAstOutput {
        target_symbol: target_symbol.to_string(),
        lines,
        hashline_handle,
        original_lines,
        kept_lines,
    }
}

/// Drops noisy hub anchors whose edge fanout exceeds `max_fanout`, keeping deterministic sorted IDs.
pub fn prune_hub_anchors(anchors: &[(String, usize)], max_fanout: usize) -> Vec<String> {
    let mut kept: Vec<String> = anchors
        .iter()
        .filter(|(_, fanout)| *fanout <= max_fanout)
        .map(|(name, _)| name.clone())
        .collect();
    kept.sort();
    kept.dedup();
    kept
}

/// Emits minimal 1-line `UNCHANGED:<handle>@<rev>` acknowledgement when source fingerprint matches.
pub fn unchanged_ack(handle: &str, rev: u64) -> String {
    format!("UNCHANGED:{handle}@{rev}")
}

/// Directed weighted causal graph edge prior to topological compression.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightedCausalEdge {
    /// Upstream source node ID.
    pub from: u64,
    /// Downstream target node ID.
    pub to: u64,
    /// Canonical relation label (`causes`, `supersedes`, `evidences`).
    pub relation: String,
    /// Edge weight in `Q16.16` (`0..=65_536`).
    pub weight_q16: u64,
}

/// Compressed causal chain edge produced by weight-guarded TR + degree-2 folding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FoldedEdge {
    /// Start node ID.
    pub from: u64,
    /// End node ID.
    pub to: u64,
    /// Folded path relation label.
    pub relation: String,
    /// Number of original edges folded into this edge.
    pub hops: usize,
    /// Bottleneck minimum weight along folded hops (`Q16.16`).
    pub min_weight_q16: u64,
    /// Compact serialized wire form `@<from><@<to>|<relation>|<hops>|<pct>`.
    pub wire: String,
}

/// Output of the 3-stage pre-serialization topological graph compressor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompressedTopology {
    /// Folded Steiner backbone edges sorted deterministically.
    pub edges: Vec<FoldedEdge>,
    /// Retained nodes lying along the compressed backbone.
    pub kept_nodes: Vec<u64>,
    /// Edge count prior to compression.
    pub original_edge_count: usize,
}

fn format_folded_wire(from: u64, to: u64, rel: &str, hops: usize, min_weight_q16: u64) -> String {
    let pct = (min_weight_q16
        .min(Q16_ONE)
        .saturating_mul(100)
        .saturating_add(Q16_ONE / 2))
        / Q16_ONE;
    format!("@{from}<@{to}|{rel}|{hops}|{pct}")
}

fn has_strong_alternative_path(
    edges: &[WeightedCausalEdge],
    drop_flags: &[bool],
    skip_idx: usize,
    src: u64,
    dst: u64,
    min_weight_q16: u64,
    relation: &str,
) -> bool {
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(src);
    queue.push_back(src);
    while let Some(cur) = queue.pop_front() {
        if cur == dst {
            return true;
        }
        for (idx, edge) in edges.iter().enumerate() {
            if idx == skip_idx
                || drop_flags.get(idx).copied().unwrap_or(false)
                || edge.from != cur
                || edge.relation != relation
                || edge.weight_q16 < min_weight_q16
            {
                continue;
            }
            if visited.insert(edge.to) {
                if edge.to == dst {
                    return true;
                }
                queue.push_back(edge.to);
            }
        }
    }
    false
}

/// Executes 3-stage pre-serialization causal graph compression:
/// 1. Weight-guarded and relation-guarded Transitive Reduction,
/// 2. Steiner backbone pruning preserving distinct-terminal paths,
/// 3. Degree-2 chain folding (`@from<@to|rel|hops|pct`).
pub fn compress_causal_topology(
    edges: &[WeightedCausalEdge],
    terminals: &[u64],
) -> CompressedTopology {
    // Stage 1: Relation-guarded & weight-guarded Transitive Reduction (ascending weight).
    let mut ordered: Vec<(usize, &WeightedCausalEdge)> = edges.iter().enumerate().collect();
    ordered.sort_by_key(|a| a.1.weight_q16);

    let mut drop_flags = vec![false; edges.len()];
    for (orig_idx, edge) in ordered {
        if has_strong_alternative_path(
            edges,
            &drop_flags,
            orig_idx,
            edge.from,
            edge.to,
            edge.weight_q16,
            &edge.relation,
        ) && let Some(flag) = drop_flags.get_mut(orig_idx)
        {
            *flag = true;
        }
    }

    let mut folded: Vec<FoldedEdge> = edges
        .iter()
        .enumerate()
        .filter(|(i, _)| !drop_flags.get(*i).copied().unwrap_or(false))
        .map(|(_, e)| FoldedEdge {
            wire: format_folded_wire(e.from, e.to, &e.relation, 1, e.weight_q16),
            from: e.from,
            to: e.to,
            relation: e.relation.clone(),
            hops: 1,
            min_weight_q16: e.weight_q16,
        })
        .collect();

    // Stage 2: Steiner backbone pruning preserving distinct-terminal reachability
    // before folding newly linearized interior chains.
    let term_set: BTreeSet<u64> = terminals.iter().copied().collect();
    if term_set.len() >= 2 {
        let mut fwd_reach: HashMap<u64, (u64, bool)> = HashMap::new();
        let mut q_fwd: VecDeque<(u64, u64)> = VecDeque::new();
        for &t in &term_set {
            fwd_reach.insert(t, (t, false));
            q_fwd.push_back((t, t));
        }
        while let Some((u, origin)) = q_fwd.pop_front() {
            if u != origin && term_set.contains(&u) {
                continue;
            }
            for e in &folded {
                if e.from != u {
                    continue;
                }
                let changed = match fwd_reach.get_mut(&e.to) {
                    None => {
                        fwd_reach.insert(e.to, (origin, false));
                        true
                    }
                    Some(entry) if !entry.1 && entry.0 != origin => {
                        entry.1 = true;
                        true
                    }
                    _ => false,
                };
                if changed {
                    q_fwd.push_back((e.to, origin));
                }
            }
        }

        let mut rev_reach: HashMap<u64, (u64, bool)> = HashMap::new();
        let mut q_rev: VecDeque<(u64, u64)> = VecDeque::new();
        for &t in &term_set {
            rev_reach.insert(t, (t, false));
            q_rev.push_back((t, t));
        }
        while let Some((v, dest)) = q_rev.pop_front() {
            if v != dest && term_set.contains(&v) {
                continue;
            }
            for e in &folded {
                if e.to != v {
                    continue;
                }
                let changed = match rev_reach.get_mut(&e.from) {
                    None => {
                        rev_reach.insert(e.from, (dest, false));
                        true
                    }
                    Some(entry) if !entry.1 && entry.0 != dest => {
                        entry.1 = true;
                        true
                    }
                    _ => false,
                };
                if changed {
                    q_rev.push_back((e.from, dest));
                }
            }
        }

        folded.retain(|e| {
            let Some(&(src_t, src_multi)) = fwd_reach.get(&e.from) else {
                return false;
            };
            let Some(&(dst_t, dst_multi)) = rev_reach.get(&e.to) else {
                return false;
            };
            if !src_multi && term_set.contains(&e.to) && src_t == e.to {
                return false;
            }
            src_multi || dst_multi || src_t != dst_t
        });
    }

    // Stage 3: Degree-2 chain folding over non-terminal linear interior nodes.
    loop {
        let mut nodes = BTreeSet::new();
        for e in &folded {
            nodes.insert(e.from);
            nodes.insert(e.to);
        }
        let mut merged_any = false;
        for mid in nodes {
            if term_set.contains(&mid) {
                continue;
            }
            let incoming: Vec<usize> = folded
                .iter()
                .enumerate()
                .filter(|(_, e)| e.to == mid)
                .map(|(i, _)| i)
                .collect();
            let outgoing: Vec<usize> = folded
                .iter()
                .enumerate()
                .filter(|(_, e)| e.from == mid)
                .map(|(i, _)| i)
                .collect();
            if incoming.len() == 1 && outgoing.len() == 1 {
                let in_idx = incoming.first().copied().unwrap_or(usize::MAX);
                let out_idx = outgoing.first().copied().unwrap_or(usize::MAX);
                if in_idx != out_idx
                    && let (Some(e_in), Some(e_out)) = (folded.get(in_idx), folded.get(out_idx))
                    && e_in.relation == e_out.relation
                    && e_in.from != e_out.to
                {
                    let new_hops = e_in.hops.saturating_add(e_out.hops);
                    let new_w = e_in.min_weight_q16.min(e_out.min_weight_q16);
                    let merged = FoldedEdge {
                        wire: format_folded_wire(
                            e_in.from,
                            e_out.to,
                            &e_in.relation,
                            new_hops,
                            new_w,
                        ),
                        from: e_in.from,
                        to: e_out.to,
                        relation: e_in.relation.clone(),
                        hops: new_hops,
                        min_weight_q16: new_w,
                    };
                    let hi = in_idx.max(out_idx);
                    let lo = in_idx.min(out_idx);
                    folded.remove(hi);
                    folded.remove(lo);
                    folded.push(merged);
                    merged_any = true;
                    break;
                }
            }
        }
        if !merged_any {
            break;
        }
    }

    folded.sort_by(|a, b| {
        a.from
            .cmp(&b.from)
            .then_with(|| a.to.cmp(&b.to))
            .then_with(|| a.relation.cmp(&b.relation))
            .then_with(|| a.hops.cmp(&b.hops))
            .then_with(|| b.min_weight_q16.cmp(&a.min_weight_q16))
    });
    let mut kept = BTreeSet::new();
    for e in &folded {
        kept.insert(e.from);
        kept.insert(e.to);
    }
    for &t in terminals {
        kept.insert(t);
    }

    CompressedTopology {
        edges: folded,
        kept_nodes: kept.into_iter().collect(),
        original_edge_count: edges.len(),
    }
}

/// Closed-loop `Q16.16` velocity-form PID + AIMD token budget regulator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBudgetController {
    /// Active token allowance.
    pub budget_tokens: u64,
    /// Minimum safe floor budget.
    pub min_budget: u64,
    /// Maximum ceiling budget.
    pub max_budget: u64,
    /// Desired utilization setpoint in `Q16.16` (`65_536` = 100%).
    pub target_util_q16: u64,
    /// Prior round tracking error (`target - observed`).
    pub prev_error_q16: i64,
    /// Two-rounds-ago tracking error for discrete velocity derivative.
    pub prev2_error_q16: i64,
}

impl TokenBudgetController {
    /// Initializes controller at `initial_budget` bounded within `[min_budget, max_budget]`.
    pub fn new(
        initial_budget: u64,
        min_budget: u64,
        max_budget: u64,
        target_util_q16: u64,
    ) -> Self {
        let clamped_max = max_budget.max(min_budget);
        Self {
            budget_tokens: initial_budget.clamp(min_budget, clamped_max),
            min_budget,
            max_budget: clamped_max,
            target_util_q16: target_util_q16.clamp(1, Q16_ONE),
            prev_error_q16: 0,
            prev2_error_q16: 0,
        }
    }

    /// Updates active token budget via integer velocity PID when uncongested or AIMD multiplicative backoff (`x 0.5`) on overflow.
    pub fn update_budget_q16(&mut self, observed_util_q16: u64, congestion_hit: bool) -> u64 {
        if congestion_hit {
            // AIMD multiplicative decrease by factor 1/2.
            self.budget_tokens = (self.budget_tokens / 2).clamp(self.min_budget, self.max_budget);
            self.prev2_error_q16 = self.prev_error_q16;
            self.prev_error_q16 = 0;
            return self.budget_tokens;
        }
        let target = i64::try_from(self.target_util_q16).unwrap_or(0);
        let obs = i64::try_from(observed_util_q16.min(Q16_ONE)).unwrap_or(0);
        let err = target.saturating_sub(obs);
        // Velocity-form discrete PID step scaled to budget tokens (Kp=1/2, Ki=1/4, Kd=1/8).
        let p_term = (err.saturating_sub(self.prev_error_q16)) / 2;
        let i_term = err / 4;
        let d_term = (err
            .saturating_sub(self.prev_error_q16.saturating_mul(2))
            .saturating_add(self.prev2_error_q16))
            / 8;
        let delta_q16 = p_term.saturating_add(i_term).saturating_add(d_term);

        let cur_i = i64::try_from(self.budget_tokens).unwrap_or(i64::MAX / 2);
        let scaled_step = (cur_i.saturating_mul(delta_q16)) >> 16;
        let next =
            u64::try_from(cur_i.saturating_add(scaled_step).max(1)).unwrap_or(self.min_budget);
        self.prev2_error_q16 = self.prev_error_q16;
        self.prev_error_q16 = err;
        self.budget_tokens = next.clamp(self.min_budget, self.max_budget);
        self.budget_tokens
    }
}

/// Identifies the stop-early knee index where marginal Value-of-Information drops below `min_gain_q16`.
pub fn detect_marginal_knee_q16(marginal_gains_q16: &[u64], min_gain_q16: u64) -> usize {
    marginal_gains_q16
        .iter()
        .position(|&g| g < min_gain_q16)
        .unwrap_or(marginal_gains_q16.len())
}

/// Candidate item packed under cached-prefix discounted Value-of-Information (`Q16.16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VoiItem {
    /// Item identifier.
    pub id: u64,
    /// Marginal informational value in `Q16.16`.
    pub gain_q16: u64,
    /// Uncached raw token footprint.
    pub raw_tokens: u64,
    /// Cached prefix discount in `Q16.16` (`q * lambda`, where `65_536` = 100% free).
    pub cache_discount_q16: u64,
}

/// Packs highest VoI/effective-cost items within `budget_tokens`, applying exact `Q16.16`
/// cached-prefix cost discounting `raw_tokens * (1 - cache_discount)`.
pub fn pack_voi_knapsack_q16(items: &[VoiItem], budget_tokens: u64) -> Vec<u64> {
    let mut ranked: Vec<(u128, u64, u64, u64)> = items
        .iter()
        .filter(|item| item.gain_q16 > 0)
        .filter_map(|item| {
            let discount = item.cache_discount_q16.min(Q16_ONE);
            let factor = Q16_ONE.saturating_sub(discount);
            let scaled = u128::from(item.raw_tokens).saturating_mul(u128::from(factor));
            let eff_cost = u64::try_from(scaled >> 16).unwrap_or(u64::MAX);
            if eff_cost > budget_tokens {
                return None;
            }
            let density = if eff_cost == 0 {
                u128::MAX
            } else {
                (u128::from(item.gain_q16) << 16) / u128::from(eff_cost)
            };
            Some((density, eff_cost, item.id, item.gain_q16))
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.3.cmp(&a.3))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut chosen = Vec::new();
    let mut spent = 0_u64;
    let mut greedy_gain: u128 = 0;
    for &(_, eff_cost, id, gain) in &ranked {
        if spent.saturating_add(eff_cost) <= budget_tokens {
            spent = spent.saturating_add(eff_cost);
            greedy_gain = greedy_gain.saturating_add(u128::from(gain));
            chosen.push(id);
        }
    }

    // 0-1 knapsack 2-approximation guard: never lose to a single feasible high-gain item.
    let best_single = ranked
        .iter()
        .max_by(|a, b| a.3.cmp(&b.3).then_with(|| b.2.cmp(&a.2)));
    if let Some(&(_, _, best_id, best_gain)) = best_single
        && u128::from(best_gain) > greedy_gain
    {
        return vec![best_id];
    }
    chosen
}

/// Helper formatting fold handles using `Write` cleanly without intermediate `String` allocations.
pub fn format_slice_summary(sliced: &SlicedAstOutput) -> String {
    let mut buf = String::new();
    let _ = write!(
        buf,
        "{} ({}/{} lines)",
        sliced.hashline_handle, sliced.kept_lines, sliced.original_lines
    );
    buf
}
