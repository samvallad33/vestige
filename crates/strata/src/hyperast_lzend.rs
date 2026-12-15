//! Zero-decompression structural code history via `HyperAST` hash-consed Merkle-DAG
//! with per-subtree Bloom filters paired with append-only `LZ-End` phrase logs.

use std::collections::HashMap;

/// Immutable BLAKE3 digest identifying a deduplicated structural AST node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct AstNodeId(pub [u8; 32]);

/// Hash-consed structural AST node stored inside `HyperAstStore`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HyperAstNode {
    /// Content-addressed structural identity (`kind`, `label`, child digests).
    pub id: AstNodeId,
    /// Grammar/node kind tag.
    pub kind: String,
    /// Leaf or operator label.
    pub label: String,
    /// Ordered structural child references.
    pub children: Vec<AstNodeId>,
    /// 1024-bit cumulative subtree Bloom mask covering this node and all descendants.
    pub bloom_filter: [u64; 16],
    /// First commit SHA observed introducing this exact immutable subtree.
    pub birth_commit: String,
}

fn bloom_bits(token: &str) -> [u64; 16] {
    let digest = blake3::hash(token.as_bytes());
    let bytes = digest.as_bytes();
    let mut mask = [0_u64; 16];
    for pair_idx in 0..4_usize {
        let lo = bytes.get(pair_idx * 2).copied().unwrap_or(0);
        let hi = bytes.get(pair_idx * 2 + 1).copied().unwrap_or(0);
        let bit = usize::from(u16::from_le_bytes([lo, hi])) & 1023;
        if let Some(word) = mask.get_mut(bit >> 6) {
            *word |= 1_u64 << (bit & 63);
        }
    }
    mask
}

fn hash_ast_node(kind: &str, label: &str, children: &[AstNodeId]) -> AstNodeId {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:hyperast:node:v1");
    hasher.update(&(kind.len() as u64).to_le_bytes());
    hasher.update(kind.as_bytes());
    hasher.update(&(label.len() as u64).to_le_bytes());
    hasher.update(label.as_bytes());
    hasher.update(&(children.len() as u64).to_le_bytes());
    for child in children {
        hasher.update(&child.0);
    }
    AstNodeId(*hasher.finalize().as_bytes())
}

/// Cross-commit Merkle-DAG deduplicating identical structural AST subtrees.
#[derive(Clone, Debug, Default)]
pub struct HyperAstStore {
    nodes: HashMap<AstNodeId, HyperAstNode>,
    logical_interns: u64,
    dedup_hits: u64,
}

impl HyperAstStore {
    /// Creates an empty hash-consed `HyperAST` DAG store.
    pub fn new() -> Self {
        Self::default()
    }

    /// Interns an AST subtree under `commit`, returning existing deduplicated node when unchanged.
    ///
    /// Preserves the earliest `birth_commit` on structurally identical re-submissions.
    pub fn intern_subtree(
        &mut self,
        kind: &str,
        label: &str,
        children: &[AstNodeId],
        commit: &str,
    ) -> AstNodeId {
        self.logical_interns = self.logical_interns.saturating_add(1);
        let id = hash_ast_node(kind, label, children);
        if self.nodes.contains_key(&id) {
            self.dedup_hits = self.dedup_hits.saturating_add(1);
            return id;
        }
        let mut mask = bloom_bits(kind);
        let label_mask = bloom_bits(label);
        for (dst, src) in mask.iter_mut().zip(label_mask.iter()) {
            *dst |= *src;
        }
        for child_id in children {
            if let Some(child) = self.nodes.get(child_id) {
                for (dst, src) in mask.iter_mut().zip(child.bloom_filter.iter()) {
                    *dst |= *src;
                }
            }
        }
        self.nodes.insert(
            id,
            HyperAstNode {
                id,
                kind: kind.to_string(),
                label: label.to_string(),
                children: children.to_vec(),
                bloom_filter: mask,
                birth_commit: commit.to_string(),
            },
        );
        id
    }

    /// Returns the earliest commit SHA that introduced subtree `id`.
    pub fn birth_commit(&self, id: &AstNodeId) -> Option<&str> {
        self.nodes.get(id).map(|node| node.birth_commit.as_str())
    }

    /// Returns the node record for structural inspection.
    pub fn get(&self, id: &AstNodeId) -> Option<&HyperAstNode> {
        self.nodes.get(id)
    }

    /// Subtree Bloom check pruning subtrees that definitely exclude `token`.
    pub fn may_contain_token(&self, id: &AstNodeId, token: &str) -> bool {
        let Some(node) = self.nodes.get(id) else {
            return false;
        };
        let req = bloom_bits(token);
        node.bloom_filter
            .iter()
            .zip(req.iter())
            .all(|(&w, &r)| (w & r) == r)
    }

    /// Number of unique deduplicated AST nodes physically stored.
    pub fn unique_node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Total logical AST node insertions submitted across commits.
    pub fn logical_intern_count(&self) -> u64 {
        self.logical_interns
    }

    /// Storage reduction ratio in basis points (`0..=10_000`, e.g., `9_200` means 92.0% savings).
    pub fn dedup_ratio_bps(&self) -> u64 {
        if self.logical_interns == 0 {
            return 0;
        }
        let stored = u64::try_from(self.nodes.len()).unwrap_or(0);
        let saved = self.logical_interns.saturating_sub(stored);
        saved.saturating_mul(10_000) / self.logical_interns
    }
}

/// Phrase-aligned append-only `LZ-End` tuple anchored to an immutable phrase boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LzEndPhrase {
    /// Source phrase whose end offset anchors the prefix copy, or `None` for single-byte literal.
    pub source_phrase: Option<usize>,
    /// Total uncompressed bytes represented by this phrase (`>= 1`).
    pub len: usize,
    /// Trailing literal byte terminating this phrase.
    pub trailing_byte: u8,
    /// Cumulative uncompressed log byte offset immediately after this phrase (`exclusive`).
    pub end_offset: usize,
    /// Cumulative BLAKE3 Merkle digest after appending this phrase.
    pub merkle_digest: [u8; 32],
}

fn chain_phrase_digest(
    prev: &[u8; 32],
    source_phrase: Option<usize>,
    len: usize,
    trailing_byte: u8,
    end_offset: usize,
) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    hasher.update(b"vestige:lzend:phrase:v1");
    hasher.update(prev);
    match source_phrase {
        None => {
            hasher.update(&[0_u8]);
        }
        Some(s) => {
            hasher.update(&[1_u8]);
            hasher.update(&u64::try_from(s).unwrap_or(u64::MAX).to_le_bytes());
        }
    }
    hasher.update(&u64::try_from(len).unwrap_or(u64::MAX).to_le_bytes());
    hasher.update(&[trailing_byte]);
    hasher.update(&u64::try_from(end_offset).unwrap_or(u64::MAX).to_le_bytes());
    *hasher.finalize().as_bytes()
}

/// Zero-decompression `LZ-End` append-only segment log.
///
/// Random-access `extract_slice` operates strictly over compressed `phrases` without holding or
/// decompressing historical prefixes from byte 0.
#[derive(Clone, Debug)]
pub struct LzEndLog {
    phrases: Vec<LzEndPhrase>,
    phrase_depths: Vec<u16>,
    merkle_tip: [u8; 32],
    sealed: bool,
    /// Encoder-only sliding lookup window (never touched during `extract_slice`).
    encoder_history: Vec<u8>,
    encoder_gram_first: HashMap<u32, usize>,
}

impl Default for LzEndLog {
    fn default() -> Self {
        Self::new()
    }
}

impl LzEndLog {
    /// Creates an empty append-only `LZ-End` log anchored at the genesis digest.
    pub fn new() -> Self {
        Self {
            phrases: Vec::new(),
            phrase_depths: Vec::new(),
            merkle_tip: *blake3::hash(b"vestige:lzend:genesis:v1").as_bytes(),
            sealed: false,
            encoder_history: Vec::new(),
            encoder_gram_first: HashMap::new(),
        }
    }

    /// Total uncompressed bytes represented across all sealed `LZ-End` phrases.
    pub fn total_uncompressed_bytes(&self) -> usize {
        self.phrases.last().map_or(0, |p| p.end_offset)
    }

    /// Total phrase count stored in the compressed representation.
    pub fn phrase_count(&self) -> usize {
        self.phrases.len()
    }

    /// Drops the encoder lookup scratchpad while marking the log read-only for zero-copy reading.
    pub fn seal_for_read_only(&mut self) {
        self.sealed = true;
        self.encoder_history.clear();
        self.encoder_history.shrink_to_fit();
        self.encoder_gram_first.clear();
        self.encoder_gram_first.shrink_to_fit();
    }

    /// Returns true once `seal_for_read_only` has frozen the compressed log against further appends.
    pub fn is_sealed(&self) -> bool {
        self.sealed
    }

    /// Appends `bytes` as immutable phrase-aligned `LZ-End` records without rewriting prior phrases.
    /// Rejects mutations once `seal_for_read_only` has dropped the encoder history window.
    pub fn try_append_segment(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        if self.sealed {
            return Err("lzend_log_sealed_read_only");
        }
        self.append_segment(bytes);
        Ok(())
    }

    /// Appends `bytes` as immutable phrase-aligned `LZ-End` records without rewriting prior phrases.
    /// No-op if `seal_for_read_only` has been called.
    pub fn append_segment(&mut self, bytes: &[u8]) {
        const MAX_DEPTH: u16 = 12;
        const MAX_LOOKAHEAD: usize = 512;

        if self.sealed {
            return;
        }
        let base_offset = self.encoder_history.len();
        self.encoder_history.extend_from_slice(bytes);
        let total_len = self.encoder_history.len();

        let mut pos = base_offset;
        while pos < total_len {
            let mut chosen: Option<(usize, usize, u16)> = None;
            if pos + 4 <= total_len
                && let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) = (
                    self.encoder_history.get(pos),
                    self.encoder_history.get(pos + 1),
                    self.encoder_history.get(pos + 2),
                    self.encoder_history.get(pos + 3),
                )
            {
                let gram = u32::from_le_bytes([b0, b1, b2, b3]);
                if let Some(&src_start) = self.encoder_gram_first.get(&gram) {
                    let avail = total_len.saturating_sub(pos + 1).min(MAX_LOOKAHEAD);
                    let mut match_len = 0_usize;
                    while match_len < avail {
                        let a = self.encoder_history.get(src_start + match_len);
                        let b = self.encoder_history.get(pos + match_len);
                        if a.is_some() && a == b {
                            match_len += 1;
                        } else {
                            break;
                        }
                    }
                    if match_len >= 4 {
                        let limit_end = src_start + match_len;
                        let upper = self.phrases.partition_point(|p| p.end_offset <= limit_end);
                        if upper > 0 {
                            let cand_idx = upper - 1;
                            let span_first =
                                self.phrases.partition_point(|p| p.end_offset <= src_start);
                            let max_span_depth = self
                                .phrase_depths
                                .get(span_first..=cand_idx)
                                .unwrap_or(&[])
                                .iter()
                                .copied()
                                .max()
                                .unwrap_or(MAX_DEPTH);
                            if let Some(p_ref) = self.phrases.get(cand_idx)
                                && p_ref.end_offset > src_start
                                && max_span_depth < MAX_DEPTH
                            {
                                let copy_k = p_ref.end_offset - src_start;
                                if copy_k > 0 && pos + copy_k < total_len {
                                    chosen = Some((cand_idx, copy_k, max_span_depth));
                                }
                            }
                        }
                    }
                }
            }

            let (source_phrase, len, trailing_pos, depth) = match chosen {
                Some((src_idx, copy_k, max_span_depth)) => (
                    Some(src_idx),
                    copy_k + 1,
                    pos + copy_k,
                    max_span_depth.saturating_add(1),
                ),
                None => (None, 1, pos, 0),
            };

            let trailing_byte = self.encoder_history.get(trailing_pos).copied().unwrap_or(0);
            let new_end = pos + len;
            let digest =
                chain_phrase_digest(&self.merkle_tip, source_phrase, len, trailing_byte, new_end);
            self.merkle_tip = digest;
            self.phrases.push(LzEndPhrase {
                source_phrase,
                len,
                trailing_byte,
                end_offset: new_end,
                merkle_digest: digest,
            });
            self.phrase_depths.push(depth);

            // Register new earliest 4-grams spanning across boundaries including single-byte literals.
            let stop_reg = new_end.min(total_len.saturating_sub(3));
            let mut reg = pos.saturating_sub(3);
            while reg < stop_reg {
                if let (Some(&b0), Some(&b1), Some(&b2), Some(&b3)) = (
                    self.encoder_history.get(reg),
                    self.encoder_history.get(reg + 1),
                    self.encoder_history.get(reg + 2),
                    self.encoder_history.get(reg + 3),
                ) {
                    let gram = u32::from_le_bytes([b0, b1, b2, b3]);
                    self.encoder_gram_first.entry(gram).or_insert(reg);
                }
                reg += 1;
            }
            pos = new_end;
        }
    }

    /// Resolves a single byte at `offset` directly from `self.phrases` in bounded hop depth.
    fn extract_byte(&self, mut offset: usize) -> Option<u8> {
        let mut hops = 0_usize;
        while hops < 64 {
            let pid = self.phrases.partition_point(|p| p.end_offset <= offset);
            let phrase = self.phrases.get(pid)?;
            let phrase_start = phrase.end_offset.saturating_sub(phrase.len);
            if offset < phrase_start || offset >= phrase.end_offset {
                return None;
            }
            if offset == phrase.end_offset - 1 {
                return Some(phrase.trailing_byte);
            }
            let src_idx = phrase.source_phrase?;
            let src_phrase = self.phrases.get(src_idx)?;
            let dist_from_trailing = (phrase.end_offset - 1).saturating_sub(offset);
            offset = src_phrase.end_offset.checked_sub(dist_from_trailing)?;
            hops += 1;
        }
        None
    }

    /// Random-access slice extraction over `[start, start + len)` without decompressing from byte 0.
    pub fn extract_slice(&self, start: usize, len: usize) -> Vec<u8> {
        let total = self.total_uncompressed_bytes();
        if start >= total || len == 0 {
            return Vec::new();
        }
        let end = start.saturating_add(len).min(total);
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for pos in start..end {
            match self.extract_byte(pos) {
                Some(b) => out.push(b),
                None => break,
            }
        }
        out
    }

    /// Verifies the full append-only BLAKE3 Merkle phrase chain from genesis to `merkle_tip`.
    pub fn verify_merkle_chain(&self) -> bool {
        let mut running = *blake3::hash(b"vestige:lzend:genesis:v1").as_bytes();
        let mut expected_offset = 0_usize;
        for phrase in &self.phrases {
            if phrase.len == 0 || phrase.end_offset != expected_offset.saturating_add(phrase.len) {
                return false;
            }
            let digest = chain_phrase_digest(
                &running,
                phrase.source_phrase,
                phrase.len,
                phrase.trailing_byte,
                phrase.end_offset,
            );
            if digest != phrase.merkle_digest {
                return false;
            }
            running = digest;
            expected_offset = phrase.end_offset;
        }
        running == self.merkle_tip
    }
}
