use super::*;

/// Closed-class words that must not become proper-name tokens, plus the date deictics that are calendar words rather than names.
pub(in crate::retrieval) const STARTER_STOP: &[&str] = &[
    "what",
    "when",
    "where",
    "why",
    "which",
    "who",
    "whom",
    "whose",
    "how",
    "are",
    "is",
    "was",
    "were",
    "do",
    "does",
    "did",
    "can",
    "could",
    "will",
    "would",
    "should",
    "shall",
    "may",
    "might",
    "have",
    "has",
    "had",
    "the",
    "this",
    "that",
    "these",
    "those",
    "there",
    "here",
    "no",
    "if",
    "so",
    "but",
    "and",
    "or",
    "my",
    "your",
    "our",
    "his",
    "her",
    "their",
    "its",
    "i",
    "we",
    "you",
    "they",
    "he",
    "she",
    "it",
    "also",
    "just",
    "now",
    "then",
    "still",
    "even",
    "however",
    "though",
    "although",
    "because",
    "since",
    "after",
    "before",
    "during",
    "while",
    "today",
    "yesterday",
    "tomorrow",
    "tonight",
    "always",
    "never",
    "let",
    "not",
    "only",
    "very",
    "another",
    "other",
    "more",
    "some",
    "many",
    "most",
    "every",
    "each",
    "both",
    "all",
    "any",
    "from",
    "with",
    "into",
    "over",
    "under",
    "about",
    "again",
    "once",
    "twice",
];

pub(in crate::retrieval) const TITLE_CONNECTORS: &[&str] =
    &["and", "of", "the", "for", "in", "on", "at"];

/// Extract leading document title/header line when a multi-line passage starts with a compact header (`"{Title}\n{Body}"`, excluding trailing bracketed attachment/caption blocks), stripping trailing parenthetical disambiguators (`"Armada (novel)"` -> `"Armada"`).
pub(in crate::retrieval) fn prose_without_blip(text: &str) -> &str {
    split_attachment_caption_raw(text).0
}

/// Strip a trailing structured provenance notation (`" ->-> 1,25"`) without touching prose text.
pub(in crate::retrieval) fn strip_trailing_provenance_tag(text: &str) -> &str {
    if let Some((head, tail)) = text.rsplit_once("->->") {
        let trimmed_tail = tail.trim();
        if !trimmed_tail.is_empty()
            && trimmed_tail.len() <= 24
            && trimmed_tail
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | '-' | ' ' | '\t'))
            && trimmed_tail.chars().any(|c| c.is_ascii_digit())
        {
            return head.trim_end();
        }
    }
    text
}

pub(super) fn split_attachment_caption_raw(text: &str) -> (&str, Option<&str>) {
    let mut search_from = 0usize;
    while let Some(rel) = text[search_from..].find("\n[") {
        let nl_idx = search_from + rel;
        let after_bracket = &text[nl_idx + 2..];
        if let Some(close_rel) = after_bracket.find(']') {
            let tag = after_bracket[..close_rel].trim();
            if !tag.is_empty() && tag.len() <= 32 {
                let tag_low = tag.to_ascii_lowercase();
                let is_media_tag = matches!(
                    tag_low.as_str(),
                    "caption" | "image" | "photo" | "attachment" | "alt"
                ) || tag_low.ends_with(" caption")
                    || tag_low.ends_with(" alt")
                    || tag_low.ends_with(" attachment");
                if is_media_tag {
                    let body = &text[..nl_idx];
                    let cap = after_bracket[close_rel + 1..].trim();
                    return (body, (!cap.is_empty()).then_some(cap));
                }
            }
        }
        search_from = nl_idx + 2;
    }
    (text, None)
}

pub(in crate::retrieval) fn split_blip_caption(text: &str) -> (&str, Option<&str>) {
    let (body, cap) = split_attachment_caption_raw(text);
    (strip_trailing_provenance_tag(body), cap)
}

pub(in crate::retrieval) fn extract_header_titles(text: &str) -> Option<(&str, &str)> {
    let prose = prose_without_blip(text);
    let (first_line, rest) = prose.split_once('\n')?;
    if rest.trim().is_empty() {
        return None;
    }
    let header = first_line.trim();
    if header.is_empty()
        || header.len() > 96
        || header.starts_with('[')
        || header.starts_with("```")
        || header.ends_with(['.', '?', '!', ';'])
    {
        return None;
    }
    let word_count = header.split_whitespace().count();
    if !(1..=10).contains(&word_count) {
        return None;
    }
    if !header
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
    {
        return None;
    }
    let core = match header.find(" (") {
        Some(idx) if header.ends_with(')') && idx > 0 => header[..idx].trim(),
        _ => header,
    };
    if core.is_empty() {
        None
    } else {
        Some((header, core))
    }
}

pub(in crate::retrieval) fn extract_header_title(text: &str) -> Option<&str> {
    extract_header_titles(text).map(|(_, core)| core)
}

pub(in crate::retrieval) fn norm_span_tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

pub(in crate::retrieval) fn hash_u32_slice(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &tok in tokens {
        h ^= u64::from(tok);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Extract contiguous capitalized proper-noun entity phrases ("\u{1}ent:local_h", "\u{1}ent:kiss_and_tell") plus mid-clause single-token proper names ("\u{1}ent:ghana", "\u{1}ent:melanie") and header titles.
pub(in crate::retrieval) fn proper_entity_tokens(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if let Some(core_title) = extract_header_title(text) {
        let parts: Vec<String> = core_title
            .split(|c: char| !c.is_alphanumeric())
            .filter(|s| !s.is_empty())
            .map(|s| s.to_lowercase())
            .collect();
        if !parts.is_empty() && parts.len() <= 6 {
            out.push(format!("\u{1}ent:{}", parts.join("_")));
        }
    }

    let mut run: Vec<String> = Vec::new();
    let mut run_started_clause = true;
    let mut at_clause_start;

    let flush_run = |run: &mut Vec<String>, started_clause: bool, out: &mut Vec<String>| {
        // Trim trailing lowercase connectors if the run ended on a preposition like "Kiss and"
        while run.last().is_some_and(|s| s.starts_with('\u{2}')) {
            run.pop();
        }
        if run.len() >= 2 {
            for part in run.iter() {
                if !part.starts_with('\u{2}')
                    && part.len() >= 3
                    && !STARTER_STOP.contains(&part.as_str())
                    && !stopwords().contains(part.as_str())
                    && !MONTHS.contains(&part.as_str())
                    && !WEEKDAYS.contains(&part.as_str())
                {
                    out.push(format!("\u{1}ent:{part}"));
                }
            }
            for win in run.windows(2) {
                if !win[0].starts_with('\u{2}') && !win[1].starts_with('\u{2}') {
                    out.push(format!("\u{1}ent:{}_{}", win[0], win[1]));
                }
            }
            if run.len() <= 4 {
                let clean_parts: Vec<&str> =
                    run.iter().map(|s| s.trim_start_matches('\u{2}')).collect();
                out.push(format!("\u{1}ent:{}", clean_parts.join("_")));
            }
        } else if run.len() == 1 && !started_clause {
            let tok = &run[0];
            if tok.len() >= 3
                && !STARTER_STOP.contains(&tok.as_str())
                && !stopwords().contains(tok.as_str())
                && !MONTHS.contains(&tok.as_str())
                && !WEEKDAYS.contains(&tok.as_str())
            {
                out.push(format!("\u{1}ent:{tok}"));
            }
        }
        run.clear();
    };

    for line in text.lines() {
        at_clause_start = true;
        let mut in_mid_quote = false;
        for raw_word in line.split_whitespace() {
            let ends_hard_punct = raw_word.ends_with(['.', '?', '!', ';', ':']);
            let ends_comma = raw_word.ends_with(',');
            let starts_quote = raw_word.starts_with(['"', '\'', '“', '‘', '(', '[']);
            let closes_quote = raw_word.len() >= 2
                && raw_word
                    .trim_end_matches([',', '.', ';', ':', '!', '?'])
                    .ends_with(['"', '\'', '”', '’', ')', ']']);
            if starts_quote && !at_clause_start {
                in_mid_quote = true;
            }
            let ends_clause = ends_hard_punct || (ends_comma && !in_mid_quote);
            let w = raw_word
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '’' && c != '-');
            if w.is_empty() {
                flush_run(&mut run, run_started_clause, &mut out);
                in_mid_quote = false;
                at_clause_start = true;
                continue;
            }
            let clean = clean_contraction(w);
            let first_upper = clean.chars().next().is_some_and(|c| c.is_ascii_uppercase());
            let all_upper_acronym = clean.len() >= 2
                && clean.len() <= 6
                && clean.chars().all(|c| c.is_ascii_uppercase());
            let lower = clean.to_lowercase();
            let norm: String = lower.chars().filter(|c| c.is_alphanumeric()).collect();
            if first_upper && !norm.is_empty() && !STARTER_STOP.contains(&norm.as_str()) {
                if run.is_empty() {
                    run_started_clause = at_clause_start && !all_upper_acronym;
                }
                run.push(norm);
            } else if !run.is_empty() && TITLE_CONNECTORS.contains(&norm.as_str()) {
                // Allow up to 2 title connectors inside an active proper-noun chain (e.g. "Lord of the Rings").
                let trailing_conns = run
                    .iter()
                    .rev()
                    .take_while(|s| s.starts_with('\u{2}'))
                    .count();
                if trailing_conns < 2 {
                    run.push(format!("\u{2}{norm}"));
                } else {
                    flush_run(&mut run, run_started_clause, &mut out);
                }
            } else {
                flush_run(&mut run, run_started_clause, &mut out);
            }
            if closes_quote {
                in_mid_quote = false;
            }
            if ends_clause || closes_quote {
                flush_run(&mut run, run_started_clause, &mut out);
                at_clause_start = ends_hard_punct;
            } else {
                at_clause_start = false;
            }
        }
        flush_run(&mut run, run_started_clause, &mut out);
    }
    out
}
