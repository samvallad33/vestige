use super::*;

impl MaterializedRetrievalView {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub const fn current_lsn(&self) -> u64 {
        self.lsn
    }

    #[must_use]
    pub fn doc_count(&self) -> usize {
        self.docs.len()
    }

    #[must_use]
    pub fn doc_count_in_scope(&self, scope: &str) -> usize {
        self.scope_partitions
            .get(scope)
            .map_or(0, |part| part.doc_count)
    }

    /// Apply a Strata mutation at `lsn`.
    /// Returns `Ok(false)` on idempotent replay (`lsn <= self.lsn`), `Ok(true)` when applied.
    pub fn apply_delta(&mut self, lsn: u64, delta: ViewDelta) -> Result<bool, String> {
        if lsn == 0 {
            return Err("LSN must be >= 1".to_string());
        }
        if lsn <= self.lsn {
            return Ok(false);
        }
        match delta {
            ViewDelta::Upsert {
                doc_id,
                scope,
                tokens,
                ..
            } => {
                if let Some(&existing_ord) = self.id_to_ord.get(&doc_id) {
                    self.remove_ord(existing_ord);
                }
                let ord = self.next_ord;
                self.next_ord = self.next_ord.saturating_add(1);

                let mut term_counts: BTreeMap<String, i32> = BTreeMap::new();
                for tok in &tokens {
                    expand_qualified_tokens(tok, |t| {
                        let slot = term_counts.entry(t).or_insert(0);
                        *slot = slot.saturating_add(1);
                    });
                }
                let doc_len = u32::try_from(tokens.len()).unwrap_or(u32::MAX).max(1);
                let part = self.scope_partitions.entry(scope.clone()).or_default();
                part.doc_count = part.doc_count.saturating_add(1);
                part.total_doc_len = part.total_doc_len.saturating_add(u64::from(doc_len));
                for (term, &tf) in &term_counts {
                    part.postings_zset.insert((term.clone(), ord), tf);
                    part.dirty_terms.insert(term.clone());
                }
                self.id_to_ord.insert(doc_id.clone(), ord);
                self.docs.insert(
                    ord,
                    DocMeta {
                        doc_id,
                        scope,
                        doc_len,
                        term_counts,
                    },
                );
            }
            ViewDelta::Delete { doc_id } => {
                if let Some(ord) = self.id_to_ord.remove(&doc_id) {
                    self.remove_ord(ord);
                }
            }
        }
        self.lsn = lsn;
        Ok(true)
    }

    pub(super) fn remove_ord(&mut self, ord: u32) {
        if let Some(old) = self.docs.remove(&ord)
            && let Some(part) = self.scope_partitions.get_mut(&old.scope)
        {
            part.doc_count = part.doc_count.saturating_sub(1);
            part.total_doc_len = part.total_doc_len.saturating_sub(u64::from(old.doc_len));
            for (term, tf) in old.term_counts {
                part.postings_zset.insert((term.clone(), ord), -tf);
                part.dirty_terms.insert(term);
            }
        }
    }

    pub(super) fn rebuild_dirty_blocks_for_scope(&mut self, scope: &str) {
        let Some(part) = self.scope_partitions.get_mut(scope) else {
            return;
        };
        if part.dirty_terms.is_empty() {
            return;
        }
        let dirty: Vec<String> = std::mem::take(&mut part.dirty_terms).into_iter().collect();
        for term in dirty {
            let mut entries: Vec<(u32, u32)> = Vec::new();
            for ((t, ord), &tf) in part.postings_zset.iter() {
                if t == &term && tf > 0 {
                    entries.push((*ord, u32::try_from(tf).unwrap_or(u32::MAX)));
                }
            }
            if entries.is_empty() {
                part.term_blocks.remove(&term);
                continue;
            }
            entries.sort_by_key(|&(ord, _)| ord);
            let mut blocks: Vec<BmwBlock> =
                Vec::with_capacity(entries.len().div_ceil(BMW_BLOCK_SIZE));
            for chunk in entries.chunks(BMW_BLOCK_SIZE) {
                let mut max_tf = 0u32;
                let mut min_doc_len = u32::MAX;
                let mut max_ord = 0u32;
                for &(ord, tf) in chunk {
                    max_tf = max_tf.max(tf);
                    max_ord = max_ord.max(ord);
                    let dl = self.docs.get(&ord).map_or(1, |m| m.doc_len);
                    min_doc_len = min_doc_len.min(dl);
                }
                blocks.push(BmwBlock {
                    max_ord,
                    max_tf,
                    min_doc_len: min_doc_len.max(1),
                    postings: chunk.to_vec(),
                });
            }
            part.term_blocks.insert(term, blocks);
        }
    }

    pub(super) fn resolve_query_terms(
        part: &ScopeBmwPartition,
        query_tokens: &[String],
    ) -> BTreeSet<String> {
        let mut unique_terms: BTreeSet<String> = BTreeSet::new();
        for raw in query_tokens {
            let norm = raw.trim().to_ascii_lowercase();
            if norm.is_empty() {
                continue;
            }
            if norm.contains("::") && !part.term_blocks.contains_key(&norm) {
                for seg in norm.split("::") {
                    let clean = seg.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
                    if !clean.is_empty() {
                        unique_terms.insert(clean.to_string());
                    }
                }
            } else {
                unique_terms.insert(norm);
            }
        }
        unique_terms
    }

    /// Exact Q16.16 BM25 term contribution (`k1 = 1.2`, `b = 0.75`).
    /// Strictly monotonically increasing in `tf` and monotonically decreasing in `doc_len`,
    /// which guarantees Block-Max WAND upper-bound admissibility!
    #[must_use]
    pub fn bm25_term_score_q16(tf: u32, doc_len: u32, avgdl_q16: u64, idf_q16: u64) -> i64 {
        if tf == 0 {
            return 0;
        }
        const K1_Q16: u128 = 78_643;
        const K1_PLUS_1_Q16: u128 = 144_179;
        const ONE_MINUS_B_Q16: u128 = 16_384;
        const B_Q16: u128 = 49_152;
        const Q16: u128 = 65_536;

        let tf_q16 = u128::from(tf) << 16;
        let dl_q16 = u128::from(doc_len.max(1)) << 16;
        let avg = u128::from(avgdl_q16.max(1));

        let dl_ratio_q16 = (dl_q16 << 16) / avg;
        let norm_q16 = ONE_MINUS_B_Q16 + ((B_Q16 * dl_ratio_q16) >> 16);
        let denom_q16 = tf_q16 + ((K1_Q16 * norm_q16) >> 16);
        if denom_q16 == 0 {
            return 0;
        }
        let num_q16 = (tf_q16 * K1_PLUS_1_Q16) >> 16;
        let tf_sat_q16 = (num_q16 << 16) / denom_q16;
        let score = (u128::from(idf_q16) * tf_sat_q16) / Q16;
        i64::try_from(score).unwrap_or(i64::MAX)
    }

    #[must_use]
    pub(super) fn idf_q16(n_docs: usize, df: usize) -> u64 {
        let n = (n_docs as u64).max(1);
        let d = (df as u64).min(n);
        let ratio_scaled = ((n.saturating_sub(d).saturating_add(1)) << 16) / (d.saturating_add(1));
        let raw = log2_q16(65_536u64.saturating_add(ratio_scaled));
        raw.saturating_sub(16u64 << 16).max(1)
    }

    /// Execute Block-Max WAND search strictly in `scope`, returning top-`k` documents sorted
    /// deterministically by `(score_q16 DESC, doc_id ASC)`.
    /// Guaranteed bit-identical to exhaustive per-scope BM25 scoring.
    pub fn search_bmw(
        &mut self,
        scope: &str,
        query_tokens: &[String],
        top_k: usize,
    ) -> Vec<ScoredDoc> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        self.rebuild_dirty_blocks_for_scope(scope);
        let Some(part) = self.scope_partitions.get(scope) else {
            return Vec::new();
        };
        if part.doc_count == 0 {
            return Vec::new();
        }

        let unique_terms = Self::resolve_query_terms(part, query_tokens);
        if unique_terms.is_empty() {
            return Vec::new();
        }

        let n_docs = part.doc_count;
        let avgdl_q16 = ((part.total_doc_len << 16) / (n_docs as u64).max(1)).max(1);

        struct TermCursor<'a> {
            blocks: &'a [BmwBlock],
            idf_q16: u64,
            term_max_q16: i64,
        }

        let mut cursors: Vec<TermCursor<'_>> = Vec::new();
        for term in &unique_terms {
            if let Some(blocks) = part.term_blocks.get(term) {
                let df: usize = blocks.iter().map(|b| b.postings.len()).sum();
                let idf_q16 = Self::idf_q16(n_docs, df);
                let term_max_q16 = blocks
                    .iter()
                    .map(|b| Self::bm25_term_score_q16(b.max_tf, b.min_doc_len, avgdl_q16, idf_q16))
                    .max()
                    .unwrap_or(0);
                cursors.push(TermCursor {
                    blocks,
                    idf_q16,
                    term_max_q16,
                });
            }
        }
        if cursors.is_empty() {
            return Vec::new();
        }

        let mut block_scores: BTreeMap<u32, i64> = BTreeMap::new();
        let mut heap: BinaryHeap<Reverse<(i64, String)>> = BinaryHeap::new();

        let total_term_ub: i64 = cursors
            .iter()
            .fold(0i64, |acc, c| acc.saturating_add(c.term_max_q16));
        if total_term_ub == 0 {
            return Vec::new();
        }

        let mut max_ord_seen = 0u32;
        for c in &cursors {
            if let Some(last) = c.blocks.last() {
                max_ord_seen = max_ord_seen.max(last.max_ord);
            }
        }

        let window_stride = u32::try_from(BMW_BLOCK_SIZE).unwrap_or(128);
        let mut win_start: u32 = 0;
        let mut term_block_idx: Vec<usize> = vec![0; cursors.len()];

        while win_start <= max_ord_seen {
            let win_end = win_start.saturating_add(window_stride - 1);
            let threshold = if heap.len() >= top_k {
                heap.peek().map_or(0, |Reverse((s, _))| *s)
            } else {
                0
            };

            let mut window_ub: i64 = 0;
            for (ci, cursor) in cursors.iter().enumerate() {
                let mut bi = term_block_idx.get(ci).copied().unwrap_or(0);
                while let Some(blk) = cursor.blocks.get(bi) {
                    if blk.max_ord < win_start {
                        bi += 1;
                    } else {
                        break;
                    }
                }
                if let Some(slot) = term_block_idx.get_mut(ci) {
                    *slot = bi;
                }
                let mut scan_bi = bi;
                let mut max_for_term_in_win: i64 = 0;
                while let Some(blk) = cursor.blocks.get(scan_bi) {
                    let first_ord = blk.postings.first().map_or(u32::MAX, |&(o, _)| o);
                    if first_ord > win_end {
                        break;
                    }
                    let blk_ub = Self::bm25_term_score_q16(
                        blk.max_tf,
                        blk.min_doc_len,
                        avgdl_q16,
                        cursor.idf_q16,
                    );
                    max_for_term_in_win = max_for_term_in_win.max(blk_ub);
                    scan_bi += 1;
                }
                window_ub = window_ub.saturating_add(max_for_term_in_win);
            }

            if window_ub >= threshold && window_ub > 0 {
                block_scores.clear();
                for (ci, cursor) in cursors.iter().enumerate() {
                    let mut scan_bi = term_block_idx.get(ci).copied().unwrap_or(0);
                    while let Some(blk) = cursor.blocks.get(scan_bi) {
                        let first_ord = blk.postings.first().map_or(u32::MAX, |&(o, _)| o);
                        if first_ord > win_end {
                            break;
                        }
                        for &(ord, tf) in &blk.postings {
                            if ord < win_start {
                                continue;
                            }
                            if ord > win_end {
                                break;
                            }
                            if let Some(meta) = self.docs.get(&ord)
                                && meta.scope == scope
                            {
                                let s = Self::bm25_term_score_q16(
                                    tf,
                                    meta.doc_len,
                                    avgdl_q16,
                                    cursor.idf_q16,
                                );
                                let entry = block_scores.entry(ord).or_insert(0);
                                *entry = entry.saturating_add(s);
                            }
                        }
                        scan_bi += 1;
                    }
                }
                for (ord, score) in &block_scores {
                    if let Some(meta) = self.docs.get(ord) {
                        let cand = Reverse((*score, meta.doc_id.clone()));
                        if heap.len() < top_k {
                            heap.push(cand);
                        } else if let Some(Reverse((min_s, min_id))) = heap.peek()
                            && (*score > *min_s || (*score == *min_s && meta.doc_id < *min_id))
                        {
                            heap.pop();
                            heap.push(cand);
                        }
                    }
                }
            }

            let Some(next_start) = win_end.checked_add(1) else {
                break;
            };
            win_start = next_start;
        }

        let mut results: Vec<ScoredDoc> = heap
            .into_iter()
            .map(|Reverse((score_q16, doc_id))| ScoredDoc { doc_id, score_q16 })
            .collect();
        results.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        results
    }

    /// Reference exhaustive per-scope BM25 scorer (used by differential tests to prove 100%
    /// Block-Max WAND parity).
    pub fn search_exhaustive(
        &mut self,
        scope: &str,
        query_tokens: &[String],
        top_k: usize,
    ) -> Vec<ScoredDoc> {
        if top_k == 0 || self.docs.is_empty() {
            return Vec::new();
        }
        self.rebuild_dirty_blocks_for_scope(scope);
        let Some(part) = self.scope_partitions.get(scope) else {
            return Vec::new();
        };
        if part.doc_count == 0 {
            return Vec::new();
        }
        let unique_terms = Self::resolve_query_terms(part, query_tokens);
        let n_docs = part.doc_count;
        let avgdl_q16 = ((part.total_doc_len << 16) / (n_docs as u64).max(1)).max(1);

        let mut scores: BTreeMap<u32, i64> = BTreeMap::new();
        for term in &unique_terms {
            if let Some(blocks) = part.term_blocks.get(term) {
                let df: usize = blocks.iter().map(|b| b.postings.len()).sum();
                let idf_q16 = Self::idf_q16(n_docs, df);
                for blk in blocks {
                    for &(ord, tf) in &blk.postings {
                        if let Some(meta) = self.docs.get(&ord)
                            && meta.scope == scope
                        {
                            let s = Self::bm25_term_score_q16(tf, meta.doc_len, avgdl_q16, idf_q16);
                            let entry = scores.entry(ord).or_insert(0);
                            *entry = entry.saturating_add(s);
                        }
                    }
                }
            }
        }
        let mut results: Vec<ScoredDoc> = scores
            .into_iter()
            .filter_map(|(ord, score_q16)| {
                self.docs.get(&ord).map(|m| ScoredDoc {
                    doc_id: m.doc_id.clone(),
                    score_q16,
                })
            })
            .collect();
        results.sort_by(|a, b| {
            b.score_q16
                .cmp(&a.score_q16)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        results.truncate(top_k);
        results
    }
}
