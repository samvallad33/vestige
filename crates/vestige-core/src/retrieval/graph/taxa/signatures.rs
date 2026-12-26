use super::*;

#[inline]
pub(super) fn mark_posting_flags(ix: &Index, id: u32, max_len: usize, flags: &mut [bool]) {
    if let Some(plist) = ix.t_postings.get(id as usize)
        && plist.len() <= max_len
    {
        for &doc in plist {
            if let Some(slot) = flags.get_mut(doc as usize) {
                *slot = true;
            }
        }
    }
}

#[inline]
pub(in crate::retrieval) fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
pub(super) fn fnv1a_16(s: &str) -> u16 {
    let mut h: u32 = 0x811C_9DC5;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    ((h >> 16) ^ (h & 0xFFFF)) as u16
}

/// #814 Wilkins u64 Taxonomic Prefix Code for a vocabulary term: Packs hierarchical WordNet ancestor levels into upper bits `[63..16]` and the canonical leaf/stem hash into `[15..0]`, enabling XOR + `leading_zeros()` LCP matching.
pub(in crate::retrieval) fn wilkins_term_code_u64(word: &str) -> u64 {
    let hypers = crate::wordnet::upward_hypernyms(word, 4);
    let mut l1 = fnv1a_16(word);
    let mut l2 = l1;
    let mut l3 = l1;
    if !hypers.is_empty() {
        let len = hypers.len();
        l1 = fnv1a_16(hypers[len - 1]);
        l2 = fnv1a_16(hypers[len / 2]);
        l3 = fnv1a_16(hypers[0]);
    }
    let l0 = fnv1a_16(word);
    ((l1 as u64) << 48) | ((l2 as u64) << 32) | ((l3 as u64) << 16) | (l0 as u64)
}

/// #814 Integer Wilkins Longest-Common-Prefix taxonomic similarity in Q16.16 `[0, 65536]`.
#[inline]
pub(in crate::retrieval) fn wilkins_lcp_similarity_q16(a: u64, b: u64) -> u64 {
    let lcp = (a ^ b).leading_zeros() as u64;
    (lcp.min(64) * Q16) >> 6
}

/// Build a turn-level Wilkins code from its rarest content/entity token in `ix.vocab`.
pub(in crate::retrieval) fn turn_wilkins_code_u64(ix: &Index, ti: usize) -> u64 {
    let mut best_id: Option<(u32, u32)> = None;
    for &e in &ix.turns[ti].entities {
        let df = ix.t_stats.df.get(&e).copied().unwrap_or(u32::MAX);
        if best_id.map_or(true, |(bdf, _)| df < bdf) {
            best_id = Some((df, e));
        }
    }
    if best_id.is_none() {
        for &w in &ix.turns[ti].content {
            let df = ix.t_own_stats.df.get(&w).copied().unwrap_or(u32::MAX);
            if df >= 1 && best_id.map_or(true, |(bdf, _)| df < bdf) {
                best_id = Some((df, w));
            }
        }
    }
    let Some((_, id)) = best_id else {
        return 0;
    };
    let word = ix
        .vocab
        .names
        .get(id as usize)
        .map(String::as_str)
        .unwrap_or("")
        .strip_prefix("\u{1}ent:")
        .unwrap_or_else(|| {
            ix.vocab
                .names
                .get(id as usize)
                .map(String::as_str)
                .unwrap_or("")
        });
    wilkins_term_code_u64(word)
}

/// #815 Mooers Zatocode u128 superimposed coding (`k = 4` bit positions per token id).
#[inline]
pub(in crate::retrieval) fn zatocode_u128(ids: impl IntoIterator<Item = u32>) -> u128 {
    let mut sig: u128 = 0;
    for id in ids {
        let h1 = splitmix64(id as u64);
        let h2 = splitmix64(h1 ^ 0xA5A5_5A5A_1234_5678);
        let b0 = (h1 & 127) as u32;
        let b1 = ((h1 >> 7) & 127) as u32;
        let b2 = (h2 & 127) as u32;
        let b3 = ((h2 >> 7) & 127) as u32;
        sig |= (1u128 << b0) | (1u128 << b1) | (1u128 << b2) | (1u128 << b3);
    }
    sig
}

/// Bitwise Zatocode intersection score normalized against query signature weight in Q16.16.
#[inline]
pub(in crate::retrieval) fn zatocode_overlap_q16(q_sig: u128, doc_sig: u128) -> u64 {
    let q_bits = q_sig.count_ones() as u64;
    if q_bits == 0 || doc_sig == 0 {
        return 0;
    }
    let hit = (q_sig & doc_sig).count_ones() as u64;
    (hit.saturating_mul(Q16)) / q_bits
}

/// Flipped WordNet Document->Query Hypernym, Holonym (#p/#m) & Gloss Check (#818/#814): Checks rare content words (`df <= max_rare_df`) in turn `ti` and tests whether any of their WordNet `holonyms_and_upward(..., 3)` or `gloss_and_compound_concepts` match a query concept string in `q_concepts`, caching per-vocab-id decisions across the query scan.
pub(super) fn doc_upward_hypernyms_match_query(
    ix: &Index,
    ti: usize,
    q_concepts: &[String],
    max_rare_df: u32,
    cache: &mut std::collections::BTreeMap<u32, u64>,
) -> u64 {
    let mut hit_mask = 0u64;
    if q_concepts.is_empty() {
        return 0;
    }
    for &cid in &ix.turns[ti].content {
        if let Some(&cached) = cache.get(&cid) {
            hit_mask |= cached;
            continue;
        }
        let df = ix.t_own_stats.df.get(&cid).copied().unwrap_or(0);
        if df == 0 || df > max_rare_df {
            cache.insert(cid, 0);
            continue;
        }
        let Some(raw) = ix.vocab.names.get(cid as usize) else {
            cache.insert(cid, 0);
            continue;
        };
        if raw.starts_with('\u{1}') || raw.len() < 3 {
            cache.insert(cid, 0);
            continue;
        }
        let mut bit_val = 0u64;
        for hyp in crate::wordnet::holonyms_and_upward(raw.as_str(), 3)
            .into_iter()
            .chain(crate::wordnet::gloss_and_compound_concepts(raw.as_str()))
        {
            if q_concepts.iter().any(|qc| qc == hyp) {
                let bit = (splitmix64((cid as u64) ^ 0x9999) & 63) as u32;
                bit_val |= 1u64 << bit;
            }
        }
        cache.insert(cid, bit_val);
        hit_mask |= bit_val;
    }
    hit_mask
}

/// Durable Experiencer Preference Register (`PrefRegister`): Indexes durable constraint/standing-directive turns with their u128 Zatocode over entity/vocab tokens for zero-overlap lifestyle/preference routing.
#[derive(Clone, Debug, Default)]
pub(in crate::retrieval) struct PrefRegister {
    pub(in crate::retrieval) entries: Vec<(usize, u128)>,
}

impl PrefRegister {
    pub(in crate::retrieval) fn build(ix: &Index) -> Self {
        let mut entries = Vec::new();
        for (ti, t) in ix.turns.iter().enumerate() {
            if !turn_is_superseded(ix, ti) && (t.is_personal_constraint || t.is_standing_policy) {
                let code = zatocode_u128(
                    t.role_objs
                        .iter()
                        .copied()
                        .chain(t.entities.iter().copied())
                        .chain(t.content.iter().copied().take(8)),
                );
                entries.push((ti, code));
            }
        }
        Self { entries }
    }

    pub(in crate::retrieval) fn resonance_q16(&self, q_code: u128, ti: usize) -> u64 {
        if let Some((_, d_code)) = self.entries.iter().find(|&&(etri, _)| etri == ti) {
            zatocode_overlap_q16(q_code, *d_code)
        } else {
            0
        }
    }
}

/// Conditional Deficit-Gated Corpus Rescue (`Deficit A` / `Deficit B` / `preference`): Scans unseated corpus turns `0..nt` using widened ConceptNet (48), flipped WordNet doc->query upward hypernyms, Wilkins LCP, Zatocode u128, and Durable PrefRegister, promoting speaker-aligned taxonomic/preference matches into Top-5 (`1..4`) when `deficit_a` fires.
pub(in crate::retrieval) fn fold_ascii_tokens(s: &str) -> Vec<String> {
    let mut norm = String::with_capacity(s.len());
    for ch in s.chars() {
        let low = ch.to_lowercase().next().unwrap_or(ch);
        let mapped = match low {
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'ā' => 'a',
            'è' | 'é' | 'ê' | 'ë' | 'ē' => 'e',
            'ì' | 'í' | 'î' | 'ï' | 'ī' => 'i',
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ō' | 'ø' => 'o',
            'ù' | 'ú' | 'û' | 'ü' | 'ū' => 'u',
            'ç' | 'ć' | 'č' => 'c',
            'ñ' | 'ń' => 'n',
            'ş' | 'ș' | 'ś' | 'š' => 's',
            'ț' | 'ţ' => 't',
            'ž' | 'ź' | 'ż' => 'z',
            'ł' => 'l',
            '’' => '\'',
            c if c.is_ascii_alphanumeric() || c == '\'' => c,
            _ => ' ',
        };
        norm.push(mapped);
    }
    norm.split_ascii_whitespace()
        .map(|t| t.trim_matches('\''))
        .filter(|t| !t.is_empty())
        .map(ToString::to_string)
        .collect()
}
