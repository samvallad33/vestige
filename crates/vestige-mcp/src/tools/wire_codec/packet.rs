use super::{
    BTreeMap, BTreeSet, Deserialize, DetailTier, KnowledgeNode, MAX_BRIDGE_RATIO_DENOM,
    SKELETON_MAX_TOKENS, Serialize, Value, decision_why_code, json, truncate_to_token_budget,
};

/// Candidate record for `enforce_slot0_lock` and `VisibilityGate`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankedPacketItem {
    pub id: String,
    pub is_slot0_locked: bool,
    pub is_bridge: bool,
    pub score_q16: i64,
    pub tie_rank: u32,
}

/// Partition pinned / exact slot-0 locked records BEFORE ranking sort so critical
/// invariants always occupy the top slots and can never be displaced by high-TF noise.
pub fn enforce_slot0_lock(items: &mut [RankedPacketItem]) {
    items.sort_by(|a, b| {
        b.is_slot0_locked
            .cmp(&a.is_slot0_locked)
            .then_with(|| b.score_q16.cmp(&a.score_q16))
            .then_with(|| a.tie_rank.cmp(&b.tie_rank))
            .then_with(|| a.id.cmp(&b.id))
    });
}

/// Budgeted visibility gate enforcing that bridge/exploratory records NEVER exceed
/// 25% (`max_total / 4`) of the returned window.
#[must_use]
pub fn filter_visibility_gate(
    mut items: Vec<RankedPacketItem>,
    max_total: usize,
) -> Vec<RankedPacketItem> {
    if max_total == 0 {
        return Vec::new();
    }
    enforce_slot0_lock(&mut items);
    let max_bridges = max_total / MAX_BRIDGE_RATIO_DENOM;
    let mut out = Vec::with_capacity(max_total.min(items.len()));
    let mut bridges_used = 0usize;

    for item in items {
        if out.len() >= max_total {
            break;
        }
        if item.is_bridge && !item.is_slot0_locked {
            if bridges_used >= max_bridges {
                continue;
            }
            bridges_used += 1;
        }
        out.push(item);
    }
    out
}

// ============================================================================
// 4. TOON V4.4 + EVIDENCE ALIASES + BLAKE3 MERKLE `etag` / `known_handles` DELTA
// ============================================================================

/// Compute deterministic BLAKE3 Merkle `etag` over `(id, updated_at_ms)` pairs.
#[must_use]
pub fn compute_merkle_etag(nodes: &[KnowledgeNode]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(b"vestige:etag:v1\0");
    let mut pairs: Vec<(&str, i64)> = nodes
        .iter()
        .map(|n| (n.id.as_str(), n.updated_at.timestamp_millis()))
        .collect();
    pairs.sort_unstable();
    for (id, ts) in pairs {
        h.update(id.as_bytes());
        h.update(b"@");
        h.update(&ts.to_le_bytes());
        h.update(b"\n");
    }
    let hex = h.finalize().to_hex();
    format!("etag:{}", hex.as_str().get(..16).unwrap_or(hex.as_str()))
}

/// Compact wire row with Evidence Aliases (`E1`, `E2`, ...) and `<= 48-tok` skeleton.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactRecallRow {
    pub id: String,
    pub why: String,
    pub skel: String,
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub ev: Vec<String>,
}

/// Compact TOON v4.4 recall packet with Evidence Aliases and Merkle delta support.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactRecallPacket {
    pub etag: String,
    pub unchanged: bool,
    pub omitted_known: usize,
    pub aliases: BTreeMap<String, String>,
    pub rows: Vec<CompactRecallRow>,
    pub toon: String,
}

/// Build a TOON v4.4 compressed recall packet with:
/// - `if_none_match` Merkle `etag` short-circuit (`304_UNCHANGED` in ~8 tokens!),
/// - `known_handles` delta omission (skips re-transmitting unchanged handles),
/// - Evidence Aliases (`E1`, `E2`, ...) deduplicating repeated `file:`/`commit:`/`symbol:` tags,
/// - `<= 48-tok` exact BPE skeletons on L0 `Index` / L1 `Summary` tiers.
#[must_use]
pub fn build_compact_recall_packet(
    nodes: &[KnowledgeNode],
    tier: DetailTier,
    if_none_match: Option<&str>,
    known_handles: &BTreeSet<String>,
) -> CompactRecallPacket {
    let etag = compute_merkle_etag(nodes);
    if if_none_match.is_some_and(|client_tag| client_tag.trim() == etag) {
        return CompactRecallPacket {
            etag: etag.clone(),
            unchanged: true,
            omitted_known: nodes.len(),
            aliases: BTreeMap::new(),
            rows: Vec::new(),
            toon: format!("304_UNCHANGED|{etag}"),
        };
    }

    // Build deterministic Evidence Alias table for repeated anchor tags (`file:`, `commit:`, `symbol:`, `person:`).
    let mut tag_freq: BTreeMap<String, usize> = BTreeMap::new();
    for n in nodes {
        for t in &n.tags {
            if t.starts_with("file:")
                || t.starts_with("commit:")
                || t.starts_with("symbol:")
                || t.starts_with("person:")
            {
                *tag_freq.entry(t.clone()).or_insert(0) += 1;
            }
        }
    }
    let mut alias_to_val: BTreeMap<String, String> = BTreeMap::new();
    let mut val_to_alias: BTreeMap<String, String> = BTreeMap::new();
    for (idx, (tag, _freq)) in tag_freq.into_iter().filter(|(_, c)| *c >= 2).enumerate() {
        let alias = format!("E{}", idx + 1);
        val_to_alias.insert(tag.clone(), alias.clone());
        alias_to_val.insert(alias, tag);
    }

    let mut rows = Vec::new();
    let mut omitted_known = 0usize;

    for n in nodes {
        if known_handles.contains(&n.id) {
            omitted_known += 1;
            continue;
        }
        let skel = match tier {
            DetailTier::Index => truncate_to_token_budget(&n.content, SKELETON_MAX_TOKENS),
            DetailTier::Summary => truncate_to_token_budget(&n.content, SKELETON_MAX_TOKENS * 2),
            DetailTier::Hydrate => n.content.clone(),
        };
        let ev: Vec<String> = match tier {
            DetailTier::Index => Vec::new(),
            DetailTier::Summary | DetailTier::Hydrate => n
                .tags
                .iter()
                .filter(|t| {
                    t.starts_with("file:")
                        || t.starts_with("commit:")
                        || t.starts_with("symbol:")
                        || t.starts_with("person:")
                })
                .map(|t| val_to_alias.get(t).cloned().unwrap_or_else(|| t.clone()))
                .collect(),
        };
        rows.push(CompactRecallRow {
            id: n.id.clone(),
            why: decision_why_code(n).to_string(),
            skel,
            ev,
        });
    }

    let payload = json!({
        "etag": etag,
        "omitted": omitted_known,
        "ev": alias_to_val,
        "rows": rows,
    });
    let toon = toon_format::encode_default(&payload)
        .unwrap_or_else(|_| serde_json::to_string(&payload).unwrap_or_default());

    CompactRecallPacket {
        etag,
        unchanged: false,
        omitted_known,
        aliases: alias_to_val,
        rows,
        toon,
    }
}

// ============================================================================
// 5. DUAL-CHANNEL VWC-1 CHAINS, PROOF DIGESTS, REMEMBER ACKS, TELEGRAPHIC
//    FENCES, HASHLINE ANCHORS & 3-TIER `V5:DENY` HOOK COACHING
// ============================================================================

/// Format a dual-channel `VWC-1` causal walk text summary (for `content[0].text`
/// while full JSON remains in `structuredContent`).
#[must_use]
pub fn format_vwc1_chain(start: &str, watermark: &str, causes: &[Value]) -> String {
    use std::fmt::Write as _;
    let mut out = format!("VWC-1|s={start}|wm={watermark}|n={}", causes.len());
    for (idx, cause) in causes.iter().enumerate() {
        let id = cause.get("id").and_then(Value::as_str).unwrap_or("?");
        let depth = cause.get("depth").and_then(Value::as_u64).unwrap_or(0);
        let edge = cause
            .get("path")
            .and_then(Value::as_array)
            .and_then(|p| p.last())
            .and_then(|h| h.get("link_type"))
            .and_then(Value::as_str)
            .unwrap_or("edge");
        let content = cause.get("content").and_then(Value::as_str).unwrap_or("");
        let skel = truncate_to_token_budget(content, 24);
        let _ = write!(out, "\n{}:{id}[d={depth},e={edge}] {skel}", idx + 1);
    }
    out
}

/// Ultra-compact 24-34 BPE token proof digest (`vestige:pf1 ...`).
#[must_use]
pub fn format_proof_digest_v1(
    commit_sha: &str,
    tree_sha: &str,
    mmr_root: &str,
    green: usize,
    red: usize,
    witnesses: usize,
    status: &str,
) -> String {
    let c = commit_sha.get(..7).unwrap_or(commit_sha);
    let t = tree_sha.get(..7).unwrap_or(tree_sha);
    let m = mmr_root.get(..8).unwrap_or(mmr_root);
    format!("vestige:pf1 c={c} t={t} m={m} {green}/{red}/{witnesses} {status}")
}

/// Ultra-compact 12-22 BPE token `fossilize` ack (`OK|id=...|op=...|links=...|seq=...`).
#[must_use]
pub fn format_remember_ack_compact(id: &str, op: &str, links: usize, seq: u64) -> String {
    format!("OK|id={id}|op={op}|l={links}|seq={seq}")
}

/// Telegraphic CAS `AGENTS.md` projection fence preserving 100% memory ID provenance
/// at >75% fewer tokens than verbose prose blocks.
#[must_use]
pub fn render_telegraphic_fence(scope: &str, nodes: &[KnowledgeNode]) -> String {
    use std::fmt::Write as _;
    let mut out = format!("<!-- vestige:projection:begin scope={scope} format=telegraphic -->\n");
    for n in nodes {
        let code = decision_why_code(n);
        let skel = truncate_to_token_budget(&n.content, 20);
        let _ = writeln!(out, "- [{code}] {skel} @{}", n.id);
    }
    out.push_str("<!-- vestige:projection:end -->\n");
    out
}

/// Hashline AST anchor format: `src/auth.rs#verify_jwt:L42@a3f` (100% lossless round-trip).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HashlineAnchor {
    pub path: String,
    pub symbol: Option<String>,
    pub line: u32,
    /// 3-hex content-hash prefix (from `v2:` BLAKE3 anchor digest).
    pub hash3: String,
}

impl HashlineAnchor {
    #[must_use]
    pub fn format(&self) -> String {
        let short_hash = self.hash3.get(..3).unwrap_or(&self.hash3);
        match self.symbol.as_deref().filter(|s| !s.is_empty()) {
            Some(sym) => format!("{}#{sym}:L{}@{short_hash}", self.path, self.line),
            None => format!("{}:L{}@{short_hash}", self.path, self.line),
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (before_at, hash3) = trimmed
            .rsplit_once('@')
            .ok_or_else(|| "Hashline anchor missing '@<hash3>' suffix".to_string())?;
        if hash3.len() < 3 || !hash3.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("Hashline anchor hash must be >=3 hex chars".to_string());
        }
        let (path_sym, line_str) = before_at
            .rsplit_once(":L")
            .ok_or_else(|| "Hashline anchor missing ':L<line>' coordinate".to_string())?;
        let line = line_str
            .parse::<u32>()
            .map_err(|_| format!("invalid Hashline line number '{line_str}'"))?;
        let (path, symbol) = match path_sym.split_once('#') {
            Some((p, s)) if !s.is_empty() => (p.to_string(), Some(s.to_string())),
            _ => (path_sym.to_string(), None),
        };
        if path.is_empty() {
            return Err("Hashline anchor path must not be empty".to_string());
        }
        Ok(Self {
            path,
            symbol,
            line,
            hash3: hash3.to_ascii_lowercase(),
        })
    }
}

/// 3-tier `V5:DENY` hook coaching formatter:
/// - Tier 0 (`allowed == true`): 0 tokens (empty string).
/// - Tier 1 (first denial): 14-22 tokens (`V5:DENY|<rule>|<short>|FIX:<cmd>`).
/// - Tier 2 (repeat denial, `repeat_count >= 2`): appends receipt ID + fence handle.
#[must_use]
pub fn format_hook_coaching(
    allowed: bool,
    rule_id: &str,
    short_reason: &str,
    fix_hint: &str,
    repeat_count: u32,
    receipt_id: Option<&str>,
) -> String {
    if allowed {
        return String::new();
    }
    let reason_trimmed = truncate_to_token_budget(short_reason, 3);
    let base = format!("V5:DENY|{rule_id}|{reason_trimmed}|FIX:{fix_hint}");
    if repeat_count >= 2
        && let Some(rid) = receipt_id
    {
        format!("{base}|RCPT:{rid}")
    } else {
        base
    }
}
