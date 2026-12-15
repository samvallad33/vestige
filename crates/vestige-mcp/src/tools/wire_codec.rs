//! Maximum Token-Compression Wire Stack (Phase P4 — Modules 1, 2A, 3B, 3C, 4B, 5).
//!
//! Provides exact BPE token budgeting (`bpe-openai` `o200k_base`), TOON v4.4 tabular
//! serialization (`toon-format`), Evidence Aliases, BLAKE3 Merkle `etag` / `known_handles`
//! delta skipping, fail-closed `ScopePredicate`, keyed-BLAKE3 `CursorV2`, Q16.16 Corpus
//! Shannon Information Content (`IC`), budgeted `VisibilityGate` (<=25% bridges),
//! `enforce_slot0_lock`, dual-channel `VWC-1` causal chains, 24-34 tok `vestige:proof:v1`
//! digests, 12-22 tok `remember` acks, telegraphic CAS `AGENTS.md` fences, Hashline AST
//! anchors (`src/auth.rs#verify_jwt:L42@a3f`), and 3-tier `V5:DENY` hook coaching.

use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "exact-bpe")]
use std::sync::OnceLock;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use vestige_core::KnowledgeNode;
use vestige_core::retrieval::materialized_view::log2_q16;

/// Default maximum tokens for L0 `index` memory skeletons (`<= 48` BPE tokens).
pub const SKELETON_MAX_TOKENS: usize = 48;

/// Maximum bridge fraction in `VisibilityGate` (25% = 1/4 of returned slots).
pub const MAX_BRIDGE_RATIO_DENOM: usize = 4;

// ============================================================================
// 1. BPE TOKEN COUNTER & `<= 48-TOK` SKELETONS (`o200k_base`)
// ============================================================================

#[cfg(feature = "exact-bpe")]
fn o200k_tokenizer() -> &'static bpe_openai::Tokenizer {
    static TOK: OnceLock<&'static bpe_openai::Tokenizer> = OnceLock::new();
    TOK.get_or_init(bpe_openai::o200k_base)
}

#[cfg(not(feature = "exact-bpe"))]
fn count_tokens_o200k_slim(text: &str) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut tokens = 0usize;
    while i < len {
        let mut b = bytes.get(i).copied().unwrap_or(0);
        // Optional single leading space attaches to the next word/digit/punct piece in o200k_base.
        if b == b' '
            && let Some(&next) = bytes.get(i + 1)
            && !next.is_ascii_whitespace()
        {
            i += 1;
            b = next;
        }
        if b.is_ascii_whitespace() {
            while i < len && bytes.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            tokens += 1;
        } else if b.is_ascii_digit() {
            let start = i;
            while i < len && bytes.get(i).is_some_and(u8::is_ascii_digit) {
                i += 1;
            }
            tokens += (i - start).div_ceil(3);
        } else if b.is_ascii_alphabetic() {
            let start = i;
            let first_upper = b.is_ascii_uppercase();
            i += 1;
            if first_upper && bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
                while i < len && bytes.get(i).is_some_and(u8::is_ascii_uppercase) {
                    i += 1;
                }
            } else {
                while i < len && bytes.get(i).is_some_and(u8::is_ascii_lowercase) {
                    i += 1;
                }
            }
            if bytes.get(i) == Some(&b'\'')
                && bytes
                    .get(i + 1)
                    .is_some_and(|c| matches!(c.to_ascii_lowercase(), b's' | b't' | b'm' | b'd'))
            {
                i += 2;
            }
            tokens += (i - start).div_ceil(7);
        } else if b < 0x80 {
            let start = i;
            i += 1;
            while i < len
                && bytes
                    .get(i)
                    .is_some_and(|&c| c == b && (c == b'-' || c == b'=' || c == b'_' || c == b'/'))
            {
                i += 1;
            }
            tokens += (i - start).div_ceil(4);
        } else {
            let ch_len = text
                .get(i..)
                .and_then(|s| s.chars().next())
                .map_or(1, char::len_utf8);
            i += ch_len;
            tokens += 1;
        }
    }
    tokens
}

/// `o200k_base` BPE token count for `text` (uses `bpe-openai` when `exact-bpe` is enabled,
/// or the zero-table `o200k_base` pretokenizer counter in slim default release binaries).
#[must_use]
pub fn count_tokens_o200k(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    #[cfg(feature = "exact-bpe")]
    {
        o200k_tokenizer().count(text)
    }
    #[cfg(not(feature = "exact-bpe"))]
    {
        count_tokens_o200k_slim(text)
    }
}

/// Deterministically truncate `text` to at most `max_tokens` `o200k_base` BPE tokens
/// (collapsing redundant whitespace first), guaranteeing `count_tokens_o200k(&out) <= max_tokens`.
#[must_use]
pub fn truncate_to_token_budget(text: &str, max_tokens: usize) -> String {
    let collapsed: String = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_tokens == 0 || collapsed.is_empty() {
        return String::new();
    }
    if count_tokens_o200k(&collapsed) <= max_tokens {
        return collapsed;
    }
    let words: Vec<&str> = collapsed.split(' ').collect();
    let mut lo = 0usize;
    let mut hi = words.len();
    let mut best = String::new();
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        let cand = format!("{}…", words.get(..mid).unwrap_or(&[]).join(" "));
        if count_tokens_o200k(&cand) <= max_tokens {
            best = cand;
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    if best.is_empty() {
        // Single ultra-long token fallback: trim by char binary search.
        let chars: Vec<char> = collapsed.chars().collect();
        let mut c_lo = 0usize;
        let mut c_hi = chars.len();
        while c_lo < c_hi {
            let mid = c_lo + (c_hi - c_lo).div_ceil(2);
            let mut cand: String = chars.get(..mid).unwrap_or(&[]).iter().collect();
            cand.push('…');
            if count_tokens_o200k(&cand) <= max_tokens {
                best = cand;
                c_lo = mid;
            } else {
                c_hi = mid - 1;
            }
        }
    }
    best
}

// ============================================================================
// 2. UNIFIED RECALL PLAN, FAIL-CLOSED SCOPE PREDICATE & KEYED-BLAKE3 CURSORV2
// ============================================================================

/// Progressive disclosure wire detail tier (L0 `index` default).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetailTier {
    /// L0 default: compact ID, why-code, and <=48-tok skeleton.
    #[default]
    Index,
    /// L1: adds tags, anchors, scores, and evidence aliases.
    Summary,
    /// L2: full lossless memory bodies.
    Hydrate,
}

impl DetailTier {
    #[must_use]
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("summary" | "l1" | "medium") => Self::Summary,
            Some("hydrate" | "full" | "l2" | "detailed") => Self::Hydrate,
            _ => Self::Index,
        }
    }
}

/// Fail-closed scope filter rejecting empty/control-char scopes and enforcing explicit cross-scope opt-in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScopePredicate {
    pub scope: String,
    pub include_cross_scope: bool,
}

impl ScopePredicate {
    pub fn parse(scope: Option<&str>, include_cross_scope: bool) -> Result<Self, String> {
        let s = scope.unwrap_or("user").trim();
        if s.is_empty() || s.len() > 200 || s.chars().any(char::is_control) {
            return Err("scope must be 1..=200 visible non-control characters".to_string());
        }
        Ok(Self {
            scope: s.to_string(),
            include_cross_scope,
        })
    }

    #[must_use]
    pub fn allows(&self, record_scope: &str) -> bool {
        self.include_cross_scope || record_scope == self.scope
    }
}

/// Keyed-BLAKE3 authenticated pagination cursor preventing cross-scope forgery or tampering.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CursorV2 {
    pub v: u8,
    pub scope: String,
    pub offset: usize,
    pub snapshot_seq: u64,
    pub query_digest: String,
}

impl CursorV2 {
    pub fn encode(&self, key: &[u8; 32]) -> Result<String, String> {
        let payload =
            serde_json::to_vec(self).map_err(|e| format!("cannot encode CursorV2: {e}"))?;
        let mac = blake3::keyed_hash(key, &payload);
        let mut wire = Vec::with_capacity(payload.len() + 16);
        wire.extend_from_slice(mac.as_bytes().get(..16).unwrap_or(&[0u8; 16]));
        wire.extend_from_slice(&payload);
        Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(wire))
    }

    pub fn decode(token: &str, expected_scope: &str, key: &[u8; 32]) -> Result<Self, String> {
        let wire = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(token.trim())
            .map_err(|e| format!("invalid CursorV2 encoding: {e}"))?;
        if wire.len() < 18 {
            return Err("truncated CursorV2 token".to_string());
        }
        let mac_slice = wire.get(..16).unwrap_or(&[]);
        let payload = wire.get(16..).unwrap_or(&[]);
        let expected = blake3::keyed_hash(key, payload);
        let expected_slice = expected.as_bytes().get(..16).unwrap_or(&[]);
        if !bool::from(subtle::ConstantTimeEq::ct_eq(mac_slice, expected_slice)) {
            return Err("CursorV2 authentication failed (tampered cursor)".to_string());
        }
        let cursor: Self = serde_json::from_slice(payload)
            .map_err(|e| format!("malformed CursorV2 payload: {e}"))?;
        if cursor.v != 2 {
            return Err(format!("unsupported CursorV2 version {}", cursor.v));
        }
        if cursor.scope != expected_scope {
            return Err(format!(
                "CursorV2 scope mismatch: cursor='{}' != request='{expected_scope}'",
                cursor.scope
            ));
        }
        Ok(cursor)
    }
}

/// Universal compact `DecisionWhy` classification code (`2-3` BPE tokens).
#[must_use]
pub fn decision_why_code(node: &KnowledgeNode) -> &'static str {
    if node
        .content
        .contains(vestige_core::codebase::DECISION_WHY_HEADER)
        || node
            .tags
            .iter()
            .any(|t| t == vestige_core::codebase::HAS_DECISION_WHY_TAG)
    {
        return "WHY:INV";
    }
    if node
        .tags
        .iter()
        .any(|t| t == "pinned" || t == "owner-directive" || t == "rule")
    {
        return "WHY:RULE";
    }
    match node.node_type.as_str() {
        "decision" => "WHY:DEC",
        "correction" => "WHY:FIX",
        "pattern" => "WHY:PAT",
        "procedure" => "WHY:PROC",
        _ => "WHY:FACT",
    }
}

// ============================================================================
// 3. Q16.16 CORPUS SHANNON IC, VISIBILITY GATE (<=25% BRIDGES) & SLOT-0 LOCK
// ============================================================================

/// Deterministic Q16.16 Corpus Shannon Information Content:
/// `IC(t) = -log2(df / N) = log2(N) - log2(df)` in Q16.16 (`0` when `df >= N`, higher = rarer).
/// Replaces hardcoded open-domain English stopword lists across every language!
#[must_use]
pub fn corpus_shannon_ic_q16(df: usize, n_docs: usize) -> u64 {
    if n_docs <= 1 || df == 0 {
        return 0;
    }
    let n = n_docs as u64;
    let d = (df as u64).min(n).max(1);
    log2_q16(n).saturating_sub(log2_q16(d))
}

/// Minimum Q16.16 Shannon IC threshold for a corpus token to carry prefilter signal
/// (`0.585` bits = `38_338` in Q16.16, automatically filtering tokens appearing in >66% of docs
/// on corpora with `>= 6` docs, while preserving all tokens on tiny corpora).
pub const PREFILTER_MIN_IC_Q16: u64 = 38_338;

/// Closed-class grammatical pronoun guard (strictly closed-class, zero open-domain nouns).
#[must_use]
pub fn is_closed_class_pronoun(tok_lower: &str) -> bool {
    matches!(
        tok_lower,
        "i" | "me"
            | "my"
            | "we"
            | "us"
            | "our"
            | "you"
            | "your"
            | "he"
            | "him"
            | "his"
            | "she"
            | "her"
            | "it"
            | "its"
            | "they"
            | "them"
            | "their"
            | "this"
            | "that"
            | "these"
            | "those"
            | "who"
            | "whom"
            | "whose"
            | "which"
            | "what"
            | "where"
            | "when"
            | "why"
            | "how"
            | "someone"
            | "everyone"
            | "anyone"
            | "nobody"
            | "nothing"
            | "something"
            | "everything"
    )
}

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

/// Ultra-compact 12-22 BPE token `remember` ack (`OK|id=...|op=...|links=...|seq=...`).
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
