//! Surgical def-use AST slicing with Hashline fold handles, 3-stage topological
//! graph compression (Transitive Reduction, degree-2 chain folding, Steiner backbone),
//! and closed-loop `Q16.16` velocity-form PID+AIMD VoI knapsack packing.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt::Write as _;

#[path = "ast_topo_voi/compress.rs"]
mod compress;
pub use compress::*;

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
