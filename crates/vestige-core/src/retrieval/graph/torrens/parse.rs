use super::*;

#[inline]
pub(super) fn fnv1a_u64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Strip leading numbered-list prefix (`"146. "`, `"12) "`) from a line/turn.
pub(in crate::retrieval) fn strip_leading_ordinal(text: &str) -> &str {
    let trimmed = text.trim_start();
    let bytes = trimmed.as_bytes();
    let mut i = 0;
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i < bytes.len() && (bytes[i] == b'.' || bytes[i] == b')') {
        let rest = &trimmed[i + 1..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            return rest.trim_start();
        }
    }
    trimmed
}

/// Collapse closing quotes right before possessive `'s` (`"\"Free as a Bird\"'s"` -> `"\"Free as a Bird's\""`) so multi-word quoted titles retain Saxon genitive attachment.
pub(super) fn normalize_quote_possessive(s: &str) -> String {
    if !s.contains('"') && !s.contains('”') {
        return s.to_string();
    }
    s.replace("\"'s", "'s\"")
        .replace("\"’s", "’s\"")
        .replace("”'s", "'s”")
        .replace("”’s", "’s”")
}

pub(super) fn cased_word_tokens(s: &str) -> Vec<&str> {
    s.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'' && c != '’')
        .map(|t| t.trim_matches(|c: char| c == '\'' || c == '’' || c == '-'))
        .filter(|t| !t.is_empty())
        .collect()
}

/// Closed-class derivational suffix stripping (`citizenship` -> `citizen`, `education` -> `educ`) followed by inflectional `stem`.
pub(super) fn deriv_root(word: &str) -> String {
    let mut base = word;
    for suf in [
        "ship", "hood", "ation", "tion", "ment", "ness", "ance", "ence", "ity",
    ] {
        if let Some(stripped) = base.strip_suffix(suf)
            && stripped.len() >= 4
        {
            base = stripped;
            break;
        }
    }
    stem(base)
}

#[inline]
pub(super) fn norm_lower(tok: &str) -> String {
    tok.to_lowercase().replace('’', "'")
}

#[inline]
pub(super) fn starts_upper(tok: &str) -> bool {
    tok.chars().next().is_some_and(char::is_uppercase)
}

#[inline]
pub(super) fn is_rel_pivot(low: &str) -> bool {
    matches!(
        low,
        "is" | "was" | "are" | "were" | "to" | "of" | "as" | "by" | "for"
    )
}

#[inline]
pub(super) fn is_first_person_pronoun(low: &str) -> bool {
    matches!(
        low,
        "i" | "i'm" | "i've" | "i'd" | "i'll" | "my" | "me" | "we" | "we're" | "us"
    )
}

/// Attempt to parse a single-sentence functional assertion into a `TorrensRecord`.
pub(in crate::retrieval) fn parse_torrens_sentence(
    raw_prose: &str,
    turn: usize,
) -> Option<TorrensRecord> {
    let clean_raw = strip_leading_ordinal(raw_prose).trim();
    if clean_raw.is_empty() || clean_raw.ends_with('?') || clean_raw.contains('\n') {
        return None;
    }
    let norm_quotes = normalize_quote_possessive(clean_raw);
    let clean = norm_quotes.as_str();
    // Single-sentence guard: reject multi-sentence paragraphs
    if let Some(dot_pos) = clean.find(['.', '!', '?']) {
        if dot_pos + 1 < clean.len() && clean[dot_pos + 1..].trim().len() > 2 {
            return None;
        }
    }
    let cased = cased_word_tokens(clean);
    if !(4..=26).contains(&cased.len()) {
        return None;
    }
    let lowers: Vec<String> = cased.iter().map(|t| norm_lower(t)).collect();
    // Skip first-person conversational statements ("I am ...", "My brother ...")
    if lowers.iter().enumerate().any(|(idx, w)| {
        is_first_person_pronoun(w) || (w == "our" && (idx == 0 || !starts_upper(cased[idx])))
    }) {
        return None;
    }

    // Find rightmost relational pivot leaving 1..=8 value tokens on the right, refusing to split inside capitalized proper names like `"Olga of Kiev"`.
    let n = cased.len();
    let mut split_idx: Option<usize> = None;
    let min_p = 2usize;
    let max_p = n.saturating_sub(2);
    for p in (min_p..=max_p).rev() {
        if n - 1 - p > 8 {
            break;
        }
        let lw = lowers[p].as_str();
        if !is_rel_pivot(lw) {
            continue;
        }
        if matches!(lw, "of" | "to" | "as" | "by" | "for") && starts_upper(cased[p - 1]) {
            continue;
        }
        split_idx = Some(p);
        break;
    }
    let p = split_idx?;
    let prefix_cased = &cased[..=p];
    let prefix_low = &lowers[..=p];
    let val_low_slice = &lowers[p + 1..];

    // Require at least one proper/entity token in prefix (beyond bare sentence-initial "The"/"A")
    let has_entity_in_prefix = prefix_cased.iter().enumerate().any(|(i, tok)| {
        starts_upper(tok)
            && !(i == 0 && matches!(prefix_low[0].as_str(), "the" | "a" | "an" | "in" | "on"))
    }) || (p >= 3 && prefix_low[0] != "the" && prefix_low[1] != "the");
    if !has_entity_in_prefix {
        return None;
    }

    // Check Saxon genitive `<Subj>'s <pred...> is/was <Val>` when `'s` is not inside `"The ... of ..."`
    let saxon_idx = if matches!(prefix_low[p].as_str(), "is" | "was" | "are" | "were") {
        (0..p.saturating_sub(1)).rfind(|&idx| {
            prefix_low[idx].ends_with("'s")
                && prefix_low[idx].len() > 2
                && (prefix_low[0] != "the" || !prefix_low[1..idx].iter().any(|w| w == "of"))
        })
    } else {
        None
    };

    // Extract `(subj_phrase, pred_tokens)`: Form S: `<Subj>'s <pred...> is/was <Val>` Form A: `"The <pred...> of <Subj...> is/was <Val>"` (including nested-`of` proper spans) Form A-rel: `"The <pred...> where/which/that/whom <Subj...> [is/was <verb...>] is/was <Val>"` Form B: `"<Subj...> is/was/verbs <pred...> to/of/in/as/by/for <Val>"`
    let (subj_tokens, pred_tokens_raw): (Vec<String>, Vec<String>) = if let Some(s_idx) = saxon_idx
    {
        let mut subj_vec = prefix_low[..=s_idx].to_vec();
        if subj_vec.first().map(String::as_str) == Some("the") && subj_vec.len() > 1 {
            subj_vec.remove(0);
        }
        if let Some(last) = subj_vec.last_mut()
            && let Some(base) = last.strip_suffix("'s")
        {
            *last = base.to_string();
        }
        let pred_vec = prefix_low[s_idx + 1..p].to_vec();
        if subj_vec.is_empty() || pred_vec.is_empty() {
            return None;
        }
        (subj_vec, pred_vec)
    } else if prefix_low.first().map(String::as_str) == Some("the")
        && matches!(prefix_low[p].as_str(), "is" | "was" | "are" | "were")
        && prefix_low[1..p].iter().any(|w| w == "of")
    {
        let of_pos = 1 + prefix_low[1..p].iter().position(|w| w == "of")?;
        let cap_first = ((of_pos + 1)..p).find(|&idx| {
            starts_upper(prefix_cased[idx]) && !(idx == of_pos + 1 && prefix_low[idx] == "the")
        });
        let cap_last = ((of_pos + 1)..p)
            .rev()
            .find(|&idx| starts_upper(prefix_cased[idx]));
        let has_nested_frame = if let (Some(cs), Some(ce)) = (cap_first, cap_last) {
            cs <= ce
                && (cs > of_pos + 2
                    || (cs == of_pos + 2 && prefix_low[of_pos + 1] != "the")
                    || ce + 1 < p)
        } else {
            false
        };
        if has_nested_frame && let (Some(cs), Some(ce)) = (cap_first, cap_last) {
            let subj_vec = prefix_low[cs..=ce].to_vec();
            let mut pred_vec: Vec<String> = prefix_low[1..cs]
                .iter()
                .filter(|w| !matches!(w.as_str(), "of" | "in" | "the" | "for" | "to"))
                .cloned()
                .collect();
            for w in &prefix_low[ce + 1..p] {
                if !matches!(w.as_str(), "of" | "in" | "the" | "for" | "to") {
                    pred_vec.push(w.clone());
                }
            }
            if subj_vec.is_empty() || pred_vec.is_empty() {
                return None;
            }
            (subj_vec, pred_vec)
        } else {
            // Check double-`of` functional container (`"The country of citizenship of X is Y"`): `subj` sits after the last lowercase `"of"` before proper entity `X`.
            let second_of = ((of_pos + 1)..p)
                .rfind(|&idx| prefix_low[idx] == "of" && !starts_upper(prefix_cased[idx - 1]));
            let split_of = second_of.unwrap_or(of_pos);
            let pred_slice = &prefix_low[1..split_of];
            let mut subj_slice = &prefix_low[split_of + 1..p];
            if subj_slice.first().map(String::as_str) == Some("the") && subj_slice.len() > 1 {
                subj_slice = &subj_slice[1..];
            }
            if subj_slice.is_empty() || pred_slice.is_empty() {
                return None;
            }
            (subj_slice.to_vec(), pred_slice.to_vec())
        }
    } else if prefix_low.first().map(String::as_str) == Some("the")
        && matches!(prefix_low[p].as_str(), "is" | "was" | "are" | "were")
        && prefix_low[1..p]
            .iter()
            .any(|w| matches!(w.as_str(), "where" | "which" | "that" | "whom"))
    {
        let rel_pos = 1 + prefix_low[1..p]
            .iter()
            .position(|w| matches!(w.as_str(), "where" | "which" | "that" | "whom"))?;
        let inner_aux = ((rel_pos + 1)..p)
            .find(|&idx| {
                matches!(
                    prefix_low[idx].as_str(),
                    "is" | "was" | "are" | "were" | "has" | "had" | "did"
                )
            })
            .unwrap_or(p);
        let mut subj_slice = &prefix_low[rel_pos + 1..inner_aux];
        if subj_slice.first().map(String::as_str) == Some("the") && subj_slice.len() > 1 {
            subj_slice = &subj_slice[1..];
        }
        let mut pred_vec = prefix_low[1..rel_pos].to_vec();
        if inner_aux < p {
            pred_vec.extend_from_slice(&prefix_low[inner_aux + 1..p]);
        }
        if subj_slice.is_empty() || pred_vec.is_empty() {
            return None;
        }
        (subj_slice.to_vec(), pred_vec)
    } else {
        // Find the first copula/auxiliary in Form B (`is`, `was`, `are`, `were`, `has`, `had`) first, falling back to capitalized-to-lowercase verb boundary (`"Olga of Kiev died in the city of"`).
        let mut verb_pos: Option<usize> = (1..p).find(|&idx| {
            matches!(
                prefix_low[idx].as_str(),
                "is" | "was" | "are" | "were" | "has" | "had"
            )
        });
        if verb_pos.is_none() {
            for idx in 1..p {
                let lw = prefix_low[idx].as_str();
                if !starts_upper(prefix_cased[idx]) && lw != "of" && lw != "the" && lw != "and" {
                    if prefix_cased[idx..p].iter().all(|t| !starts_upper(t)) {
                        verb_pos = Some(idx);
                        break;
                    }
                }
            }
        }
        let vp = verb_pos?;
        // Handle `"The <pred...> of <ProperSubj> is located in the city of <Val>"` in Form B:
        let nested_of = if prefix_low.first().map(String::as_str) == Some("the") && vp >= 4 {
            (2..vp.saturating_sub(1)).find(|&idx| {
                prefix_low[idx] == "of"
                    && prefix_cased[1..idx].iter().all(|t| !starts_upper(t))
                    && ((idx + 1)..vp).any(|k| starts_upper(prefix_cased[k]))
            })
        } else {
            None
        };
        if let Some(of_b) = nested_of {
            let mut subj_slice = &prefix_low[of_b + 1..vp];
            if subj_slice.first().map(String::as_str) == Some("the") && subj_slice.len() > 1 {
                subj_slice = &subj_slice[1..];
            }
            let mut pred_vec = prefix_low[1..of_b].to_vec();
            pred_vec.extend_from_slice(&prefix_low[vp..p]);
            if subj_slice.is_empty() || pred_vec.is_empty() {
                return None;
            }
            (subj_slice.to_vec(), pred_vec)
        } else {
            let mut subj_slice = &prefix_low[..vp];
            if subj_slice.first().map(String::as_str) == Some("the") && subj_slice.len() > 1 {
                subj_slice = &subj_slice[1..];
            }
            let pred_slice = &prefix_low[vp..p];
            if subj_slice.is_empty() || pred_slice.is_empty() {
                return None;
            }
            (subj_slice.to_vec(), pred_slice.to_vec())
        }
    };

    let mut val_slice = val_low_slice;
    if val_slice.first().map(String::as_str) == Some("the") && val_slice.len() > 1 {
        val_slice = &val_slice[1..];
    }
    if val_slice.is_empty() {
        return None;
    }

    let mut pred_raw: Vec<String> = Vec::new();
    let mut pred_stems: Vec<String> = Vec::new();
    for w in &pred_tokens_raw {
        if w.len() >= 3
            && !matches!(
                w.as_str(),
                "the"
                    | "was"
                    | "were"
                    | "are"
                    | "with"
                    | "for"
                    | "from"
                    | "into"
                    | "name"
                    | "current"
            )
        {
            if !pred_raw.contains(w) {
                pred_raw.push(w.clone());
            }
            let st = deriv_root(w);
            if st.len() >= 3 && !pred_stems.contains(&st) {
                pred_stems.push(st);
            }
        }
    }
    if pred_stems.is_empty() {
        return None;
    }

    let subj_phrase = subj_tokens.join(" ");
    let val_phrase = val_slice.join(" ");
    // Canonicalize functional key via multi-word/single-word WordNet primary synset when unambiguous (`chief executive officer` == `ceo`, `citizenship` -> `citizen` via `deriv_root`), dropping leading container nouns in `"country of citizenship"` so updates collide cleanly at 262k scale.
    let pred_joined = pred_raw
        .iter()
        .filter(|w| *w != "of" && *w != "in")
        .cloned()
        .collect::<Vec<_>>()
        .join(" ");
    let key_pred = if let Some(&syn) = crate::wordnet::senses(&pred_joined).first() {
        format!("syn:{syn}")
    } else if pred_stems.len() >= 2
        && pred_tokens_raw.contains(&"of".to_string())
        && let Some(last_st) = pred_stems.last()
    {
        if let Some(&syn) = pred_raw
            .last()
            .and_then(|lw| crate::wordnet::senses(lw).first())
        {
            format!("syn:{syn}")
        } else {
            last_st.clone()
        }
    } else if pred_raw.len() == 1
        && let Some(&syn) = crate::wordnet::senses(&pred_raw[0]).first()
    {
        format!("syn:{syn}")
    } else {
        pred_stems.join("_")
    };
    let key_str = format!("{subj_phrase}||{key_pred}");
    let key_hash = fnv1a_u64(key_str.as_bytes());

    Some(TorrensRecord {
        turn,
        key_hash,
        subj_phrase,
        pred_stems,
        pred_raw,
        val_phrase,
    })
}
