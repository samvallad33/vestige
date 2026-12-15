//! Corpus-frequency zero-overlap and rarity gates for query expansion.

/// True when no original query term occurs in the corpus (every `df == 0`).
pub(crate) fn ounis_zero_overlap_gate(query_term_dfs: impl IntoIterator<Item = u32>) -> bool {
    query_term_dfs.into_iter().all(|df| df == 0)
}

/// True when an individual query token is rare enough (`df <= max_rare_df`) to seed expansion.
pub(crate) fn term_rarity_gate(df: u32, max_rare_df: u32) -> bool {
    df <= max_rare_df
}
