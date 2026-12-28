use super::*;

#[inline]
pub(super) fn q16_mul(a: i64, b: i64) -> i64 {
    let prod = (a as i128).saturating_mul(b as i128) >> Q16_SHIFT;
    prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

#[inline]
pub(super) fn q16_div(num: i64, den: i64) -> i64 {
    if den == 0 {
        return 0;
    }
    let scaled = (num as i128) << Q16_SHIFT;
    (scaled / (den as i128)).clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Deterministic piecewise-linear `log2(x)` in signed `Q16.16` (zero floats).
#[inline]
pub(in crate::retrieval) fn log2_q16(x: u32) -> i64 {
    if x <= 1 {
        return 0;
    }
    let msb = (u32::BITS - 1) - x.leading_zeros();
    let int_part = (msb as i64) << Q16_SHIFT;
    let frac16 = if msb >= Q16_SHIFT {
        ((x as u64) >> (msb - Q16_SHIFT)) & 0xFFFF
    } else {
        ((x as u64) << (Q16_SHIFT - msb)) & 0xFFFF
    };
    let idx = (frac16 >> 12) as usize;
    let rem = (frac16 & 0x0FFF) as i64;
    let lo = LOG2_MANTISSA_LUT_Q16[idx];
    let hi = LOG2_MANTISSA_LUT_Q16[idx + 1];
    int_part + lo + (((hi - lo) * rem) >> 12)
}

#[inline]
pub(super) fn log2_u64_q16_signed(x: u64) -> i64 {
    if x <= 1 {
        return 0;
    }
    let msb = (u64::BITS - 1) - x.leading_zeros();
    let int_part = (msb as i64) << Q16_SHIFT;
    let frac16 = if msb >= Q16_SHIFT {
        (x >> (msb - Q16_SHIFT)) & 0xFFFF
    } else {
        (x << (Q16_SHIFT - msb)) & 0xFFFF
    };
    let idx = (frac16 >> 12) as usize;
    let rem = (frac16 & 0x0FFF) as i64;
    let lo = LOG2_MANTISSA_LUT_Q16[idx];
    let hi = LOG2_MANTISSA_LUT_Q16[idx + 1];
    int_part + lo + (((hi - lo) * rem) >> 12)
}

/// Exact integer `2^(delta_q16 / 2^16)` scaled by `2^16` for `delta_q16 <= 0`.
#[inline]
pub(super) fn exp2_neg_q16(delta_q16: i64) -> u64 {
    if delta_q16 >= 0 {
        return ONE as u64;
    }
    let neg = (-delta_q16) as u64;
    let int_shift = (neg >> Q16_SHIFT) as u32;
    if int_shift >= 16 {
        return 0;
    }
    let frac16 = neg & 0xFFFF;
    let idx = (frac16 >> 12) as usize;
    let rem = frac16 & 0x0FFF;
    let lo = EXP2_NEG_LUT_Q16[idx];
    let hi = EXP2_NEG_LUT_Q16[idx + 1];
    let base = lo.saturating_sub(((lo - hi) * rem) >> 12);
    base >> int_shift
}

/// Closed-class English wrapper/light-verb/quantifier predicate for filtering non-specific hubs.
pub(super) fn is_closed_wrapper(w: &str) -> bool {
    if w.len() < 3 || stopwords().contains(w) {
        return true;
    }
    in_closed_toks_1(w)
}

/// Closed-class imperative action, filter, decision, and advisory frame detector.
pub(in crate::retrieval) fn is_imperative_or_advisory_frame(query: &str) -> bool {
    if is_factual_past_lookup_query(query) || eff_summary_request(query) {
        return false;
    }
    let ql = query.trim().to_ascii_lowercase();
    if ql.is_empty() {
        return false;
    }
    if has_closed_cue_2(&ql) {
        return true;
    }
    const ADVISORY_CUES: &[&str] = &[
        "what should",
        "how should",
        "when should",
        "where should",
        "should i ",
        "should we ",
        "would it be",
        "could you help",
        "can you help",
        "can you recommend",
        "can you suggest",
        "help me ",
        "any ideas",
        "any suggestions",
        "any recommendations",
        "any advice",
        "any tips",
        "best way",
        "best time",
        "optimal time",
        "what's a good",
        "what is a good",
        "pros and cons",
        "what approach",
        "ways to ",
        "looking to ",
        "trying to decide",
        "pull up ",
        "filter for ",
        "recommend",
        "suggest",
    ];
    ADVISORY_CUES.iter().any(|&c| ql.contains(c))
}

/// Closed-class RST salience multiplier in `Q16.16` (`SIGDIAL 2010 W10-4327`): - `0.5x` (`32_768`) for Ono epistemic-hedge / concession / phatic satellite turns - `1.5x` (`98_304`) for Marcu priority / causal / evaluative nucleus turns - `1.0x` (`65_536`) neutral (or `1.25x` when a substantive nucleus overrides a mild hedge).
pub(in crate::retrieval) fn rst_nucleus_multiplier_q16(text: &str) -> i64 {
    let low = text.trim().to_ascii_lowercase();
    if low.is_empty() {
        return RST_ONO_HEDGE_Q16;
    }
    const ONO_HEDGE_SATELLITES: &[&str] = &[
        "i'm not sure",
        "i\u{2019}m not sure",
        "i am not sure",
        "not really sure",
        "not sure",
        "i guess",
        "maybe",
        "perhaps",
        "hard to say",
        "who knows",
        "i suppose",
        "that's true, though",
        "that\u{2019}s true, though",
        "fair enough",
        "good point",
        "makes sense",
        "sounds good",
        "sounds great",
        "will do",
        "got it",
    ];
    const MARCU_NUCLEUS_MARKERS: &[&str] = &[
        "top priority",
        "number one",
        "most important",
        "main priority",
        "key lesson",
        "learned that",
        "learned from",
        "emphasized",
        "crucial",
        "essential",
        "non-negotiable",
        "dealbreaker",
        "must have",
        "because ",
        "the reason",
        "since i ",
        "as a result",
        "therefore",
        "strictly ",
        "never trust",
    ];

    let has_hedge = ONO_HEDGE_SATELLITES.iter().any(|&m| low.contains(m));
    let has_nucleus = MARCU_NUCLEUS_MARKERS.iter().any(|&m| low.contains(m));
    match (has_nucleus, has_hedge) {
        (true, false) => RST_MARCU_NUCLEUS_Q16,
        (false, true) => RST_ONO_HEDGE_Q16,
        (true, true) => {
            let word_cnt = low.split_whitespace().count();
            let starts_hedge = ONO_HEDGE_SATELLITES.iter().any(|&m| low.starts_with(m));
            if starts_hedge && word_cnt <= 12 {
                RST_ONO_HEDGE_Q16
            } else {
                (5 * ONE) / 4
            }
        }
        (false, false) => RST_NEUTRAL_Q16,
    }
}

/// Extract normalized content tokens, splitting hyphenated compounds (`"4-bedroom"` -> `"bedroom"`, `"non-transparent"` -> `"transparent"`) without mutating UTF-8 char boundaries.
pub(super) fn extract_substantive_atoms(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut push_atom = |w: &str| {
        if w.len() < 3 || is_closed_wrapper(w) {
            return;
        }
        if !w.chars().any(char::is_alphabetic) {
            return;
        }
        if !out.iter().any(|x| x == w) {
            out.push(w.to_string());
        }
    };
    // Preserve hyphenated sub-constituents alongside standard tokenizer output.
    for raw_ws in text.split_whitespace() {
        let low = raw_ws.to_ascii_lowercase();
        if low.contains('-') {
            for part in low.split('-') {
                let clean = part.trim_matches(|c: char| !c.is_alphabetic());
                if clean.len() >= 3 {
                    push_atom(clean);
                }
            }
        }
    }
    for tok in raw_tokens(text) {
        push_atom(&tok);
    }
    out
}

pub(super) fn extract_turn_lex_units(text: &str) -> TurnLexUnits {
    let toks = raw_tokens(text);
    let raw_len = toks.len() as u32;
    let mut stop_or_wrapper_len: u32 = 0;
    let mut units: BTreeMap<String, u32> = BTreeMap::new();
    let mut total_units: u32 = 0;
    let mut content_tokens: Vec<String> = Vec::new();
    let mut prev_content: Option<String> = None;

    for tok in toks {
        let is_wrap = is_closed_wrapper(&tok) || !tok.chars().any(char::is_alphabetic);
        if is_wrap {
            stop_or_wrapper_len += 1;
            *units.entry(STOP_BUCKET_KEY.to_string()).or_insert(0) += 1;
            total_units += 1;
            // Allow single short function/hyphen breaks only on non-clause tokens; break bigram chain.
            prev_content = None;
        } else {
            *units.entry(tok.clone()).or_insert(0) += 1;
            total_units += 1;
            if let Some(ref prev) = prev_content {
                // SALMA 2026 modifier-head bigram preservation `(m, h)` (weighted x2 so low-frequency attribute-bound modifiers are not washed out by unigrams).
                let mut bg = String::with_capacity(prev.len() + 1 + tok.len());
                bg.push_str(prev);
                bg.push('\u{2}');
                bg.push_str(&tok);
                *units.entry(bg).or_insert(0) += 2;
                total_units += 2;
            }
            content_tokens.push(tok.clone());
            prev_content = Some(tok);
        }
    }

    // Also include hyphenated compound head tokens (`"4-bedroom"` -> `"bedroom"`, `"non-transparent"` -> `"transparent"`).
    for raw_ws in text.split_whitespace() {
        let low = raw_ws.to_ascii_lowercase();
        if low.contains('-') {
            let parts: Vec<&str> = low
                .split('-')
                .map(|p| p.trim_matches(|c: char| !c.is_alphabetic()))
                .filter(|p| p.len() >= 3 && !is_closed_wrapper(p))
                .collect();
            for &p in &parts {
                if !content_tokens.iter().any(|c| c == p) {
                    content_tokens.push(p.to_string());
                    *units.entry(p.to_string()).or_insert(0) += 1;
                    total_units += 1;
                }
            }
            if parts.len() >= 2 {
                let mut bg = String::with_capacity(parts[0].len() + 1 + parts[1].len());
                bg.push_str(parts[0]);
                bg.push('\u{2}');
                bg.push_str(parts[1]);
                *units.entry(bg).or_insert(0) += 2;
                total_units += 2;
            }
        }
    }

    TurnLexUnits {
        units,
        total_units,
        raw_len,
        stop_or_wrapper_len,
        content_tokens,
    }
}

// ALGORITHM 4A: PURE-RUST 32KB-WINDOW HASH-CHAINED LZ77 & SYMMETRIC NCD

#[inline]
pub(super) fn lz77_hash3(bytes: &[u8], pos: usize) -> usize {
    let v = (bytes[pos] as u32) | ((bytes[pos + 1] as u32) << 8) | ((bytes[pos + 2] as u32) << 16);
    ((v.wrapping_mul(0x1E35_A7BD)) >> (32 - LZ77_HASH_BITS)) as usize & LZ77_HASH_MASK
}

/// Deterministic pure-Rust 32KB-window hash-chained LZ77 compressed bit-length estimator.
pub(in crate::retrieval) fn lz77_len(bytes: &[u8]) -> usize {
    let n = bytes.len();
    if n == 0 {
        return 0;
    }
    if n < LZ77_MIN_MATCH {
        return n * 8;
    }
    let mut head = vec![LZ77_SENTINEL; LZ77_HASH_SIZE];
    let mut prev = vec![LZ77_SENTINEL; n];
    let mut pos: usize = 0;
    let mut bits: usize = 0;

    while pos < n {
        if pos + LZ77_MIN_MATCH <= n {
            let h = lz77_hash3(bytes, pos);
            let mut cand = head[h];
            let mut best_len: usize = 0;
            let mut steps: usize = 0;
            let max_here = LZ77_MAX_MATCH.min(n - pos);

            while cand != LZ77_SENTINEL && steps < LZ77_MAX_CHAIN {
                let c = cand as usize;
                if pos.saturating_sub(c) > LZ77_WINDOW {
                    break;
                }
                if best_len < LZ77_MIN_MATCH || bytes[c + best_len] == bytes[pos + best_len] {
                    let mut m = 0usize;
                    while m < max_here && bytes[c + m] == bytes[pos + m] {
                        m += 1;
                    }
                    if m > best_len {
                        best_len = m;
                        if best_len >= max_here {
                            break;
                        }
                    }
                }
                cand = prev[c];
                steps += 1;
            }

            if best_len >= LZ77_MIN_MATCH {
                bits += 16; // 16-bit DEFLATE-style (len, dist) match token
                let end_ins = (pos + best_len).min(n.saturating_sub(LZ77_MIN_MATCH - 1));
                for p in pos..end_ins {
                    let hp = lz77_hash3(bytes, p);
                    prev[p] = head[hp];
                    head[hp] = p as u32;
                }
                pos += best_len;
            } else {
                prev[pos] = head[h];
                head[h] = pos as u32;
                bits += 8; // 8-bit literal byte
                pos += 1;
            }
        } else {
            bits += 8;
            pos += 1;
        }
    }
    bits
}

pub(super) fn lz77_len_concat(a: &[u8], b: &[u8]) -> usize {
    let mut buf = Vec::with_capacity(a.len() + 1 + b.len());
    buf.extend_from_slice(a);
    buf.push(b' ');
    buf.extend_from_slice(b);
    lz77_len(&buf)
}

/// Symmetric Normalized Compression Similarity `NCS(a, b) = 1 - NCD(a, b)` in `Q16.16` (`Jiang et al., Findings of ACL 2023`).
pub(in crate::retrieval) fn ncd_similarity_q16(a: &[u8], b: &[u8]) -> i64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let ca = lz77_len(a) as i64;
    let cb = lz77_len(b) as i64;
    let cab = lz77_len_concat(a, b) as i64;
    let cba = lz77_len_concat(b, a) as i64;
    let c_sym = (cab + cba) / 2;
    let denom = ca.max(cb).max(1);
    let num = (c_sym - ca.min(cb)).max(0);
    let ncd_q16 = q16_div(num, denom).clamp(0, ONE);
    (ONE - ncd_q16).max(0)
}
