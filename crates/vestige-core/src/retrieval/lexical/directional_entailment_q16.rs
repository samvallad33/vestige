//! DIH-PCE: Kotlerman `balAPinc` Directional Entailment over Explicit Concept Lists (`Q16.16`).
//!
//! Implements the Distributional Inclusion Hypothesis (`balAPinc = sqrt(APinc(u->v) * LIN(u,v))`)
//! in pure integer `Q16.16` over zero-vector explicit concept signatures drawn strictly from
//! exact stems, WordNet 3.1 upward hypernyms, ConceptNet 5.7 4-rel neighbors, and Roget 1911 heads.

use crate::retrieval::*;

const Q16: u64 = 65_536;

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = 1u128 << ((128 - n.leading_zeros()).div_ceil(2));
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

#[inline]
fn fnv1a_32(tag: u8, s: &str) -> u32 {
    let mut h: u32 = 2_166_136_261 ^ (tag as u32);
    for &b in s.as_bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16_777_619);
    }
    h
}

/// Ranked sparse explicit concept list (up to 32 features sorted descending by Q16 weight).
pub(in crate::retrieval) struct ConceptListQ16 {
    pub(in crate::retrieval) feats: Vec<(u32, u64)>,
}

impl ConceptListQ16 {
    /// Build a top-32 ranked explicit concept list from surface content words.
    pub(in crate::retrieval) fn from_words(words: &[String]) -> Self {
        let mut acc: DetHashMap<u32, u64> = DetHashMap::default();
        let mut add = |key: u32, w: u64| {
            acc.entry(key)
                .and_modify(|cur| {
                    if w > *cur {
                        *cur = w;
                    }
                })
                .or_insert(w);
        };

        for raw in words.iter().take(24) {
            let low = raw.to_ascii_lowercase();
            if low.len() < 3 || !is_content(&low) {
                continue;
            }
            let st = stem(&low);
            add(fnv1a_32(1, &low), Q16);
            if st.len() >= 3 {
                add(fnv1a_32(1, &st), (Q16 * 9) / 10);
            }
            // WordNet 3.1 hypernyms / gloss lemmas (hops 1..=2)
            for (hi, h) in crate::wordnet::holonyms_and_upward(&low, 2)
                .into_iter()
                .take(6)
                .enumerate()
            {
                if h.len() >= 3 && is_content(&h) {
                    let w = if hi < 3 { (Q16 * 7) / 10 } else { Q16 >> 1 };
                    add(fnv1a_32(2, &h), w);
                }
            }
            for gl in crate::wordnet::gloss_and_compound_concepts(&low)
                .into_iter()
                .take(6)
            {
                if gl.len() >= 3 && is_content(&gl) {
                    add(fnv1a_32(2, &gl), (Q16 * 3) / 5);
                }
            }
            // All-POS (verb/adj/adv) WordNet 3.1 forward + reverse gloss concepts (`C-EGOR`)
            for ag in crate::wordnet::all_pos_gloss_concepts(&low, 5) {
                if ag.len() >= 4 && is_content(&ag) {
                    add(fnv1a_32(2, &ag), (Q16 * 11) / 20);
                }
            }
            // ConceptNet 5.7 neighbors
            for (cn, _) in crate::conceptnet::two_hop_neighbors(&low, 8) {
                if cn.len() >= 3 && is_content(cn) {
                    add(fnv1a_32(2, cn), (Q16 * 11) / 20);
                }
            }
            // Roget 1911 thesaurus category peers (first 4)
            for (rp, _) in crate::roget::conceptual_neighbors(&low, 4) {
                if rp.len() >= 3 && is_content(rp) {
                    add(fnv1a_32(3, rp), (Q16 * 9) / 20);
                }
            }
        }

        let mut feats: Vec<(u32, u64)> = acc.into_iter().collect();
        feats.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        feats.truncate(32);
        Self { feats }
    }
}

/// Asymmetric Kotlerman APinc(u -> v) in Q16.16.
pub(in crate::retrieval) fn apinc_q16(u: &ConceptListQ16, v: &ConceptListQ16) -> (u64, u32) {
    if u.feats.is_empty() || v.feats.is_empty() {
        return (0, 0);
    }
    let v_len = v.feats.len() as u64;
    let mut v_rank: DetHashMap<u32, u64> = DetHashMap::default();
    for (idx, &(fid, _)) in v.feats.iter().enumerate() {
        v_rank.insert(fid, (idx + 1) as u64);
    }

    let mut included = 0u64;
    let mut sum_q16: u128 = 0;
    for (idx, &(fid, _)) in u.feats.iter().enumerate() {
        let r = (idx + 1) as u64;
        if let Some(&vr) = v_rank.get(&fid) {
            included += 1;
            let prec_q16 = (included * Q16) / r;
            let rel_v_q16 = Q16.saturating_sub((vr * Q16) / (v_len + 1));
            sum_q16 += (prec_q16 as u128 * rel_v_q16 as u128) >> 16;
        }
    }
    let ap = (sum_q16 / u.feats.len() as u128).min(Q16 as u128) as u64;
    (ap, included as u32)
}

/// Symmetric Lin similarity LIN(u, v) in Q16.16.
pub(in crate::retrieval) fn lin_q16(u: &ConceptListQ16, v: &ConceptListQ16) -> u64 {
    if u.feats.is_empty() || v.feats.is_empty() {
        return 0;
    }
    let mut v_w: DetHashMap<u32, u64> = DetHashMap::default();
    let mut sum_v = 0u128;
    for &(fid, w) in &v.feats {
        v_w.insert(fid, w);
        sum_v += w as u128;
    }
    let mut sum_u = 0u128;
    let mut shared = 0u128;
    for &(fid, wu) in &u.feats {
        sum_u += wu as u128;
        if let Some(&wv) = v_w.get(&fid) {
            shared += (wu as u128) + (wv as u128);
        }
    }
    let denom = (sum_u + sum_v).max(1);
    ((shared * Q16 as u128) / denom).min(Q16 as u128) as u64
}

/// Bidirectional balanced inclusion score `max(balAPinc(u->v), balAPinc(v->u))` and overlap count.
pub(in crate::retrieval) fn bidirectional_bal_apinc_q16(
    u: &ConceptListQ16,
    v: &ConceptListQ16,
) -> (u64, u32) {
    let (ap_uv, cnt_uv) = apinc_q16(u, v);
    let (ap_vu, cnt_vu) = apinc_q16(v, u);
    let ap_max = ap_uv.max(ap_vu);
    let cnt = cnt_uv.max(cnt_vu);
    if ap_max == 0 || cnt == 0 {
        return (0, 0);
    }
    let lin = lin_q16(u, v);
    let prod = (ap_max as u128).saturating_mul(lin as u128);
    let bal = isqrt_u128(prod).min(Q16 as u128) as u64;
    (bal, cnt)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bal_apinc_rewards_directional_inclusion_and_rejects_disjoint() {
        let q =
            ConceptListQ16::from_words(&["drink".into(), "afternoon".into(), "beverage".into()]);
        let c_hit =
            ConceptListQ16::from_words(&["coffee".into(), "caffeine".into(), "afternoon".into()]);
        let c_miss =
            ConceptListQ16::from_words(&["telescope".into(), "crater".into(), "nebula".into()]);
        let (sc_hit, cnt_hit) = bidirectional_bal_apinc_q16(&q, &c_hit);
        let (sc_miss, _) = bidirectional_bal_apinc_q16(&q, &c_miss);
        assert!(cnt_hit >= 1);
        assert!(sc_hit > sc_miss);
    }
}
