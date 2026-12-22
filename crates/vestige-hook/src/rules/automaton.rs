//! Zero-dependency Aho-Corasick automaton, text normalizer, Markdown/code prose
//! extractor, and parenthetical/numeric predicate evaluators.

use std::collections::VecDeque;

#[derive(Debug, Clone)]
pub struct AhoCorasick {
    nodes: Vec<Node>,
    patterns_len: usize,
}

#[derive(Debug, Clone, Default)]
struct Node {
    edges: Vec<(u8, usize)>,
    fail: usize,
    outputs: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcMatch {
    pub pattern_idx: usize,
    pub start: usize,
    pub end: usize,
}

impl AhoCorasick {
    pub fn build(patterns: &[&[u8]]) -> Self {
        let mut nodes = vec![Node::default()];
        for (idx, pat) in patterns.iter().enumerate() {
            if pat.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in *pat {
                let found = nodes
                    .get(cur)
                    .and_then(|n| n.edges.iter().find(|&&(eb, _)| eb == b).map(|&(_, id)| id));
                cur = if let Some(next_id) = found {
                    next_id
                } else {
                    let next_id = nodes.len();
                    nodes.push(Node::default());
                    if let Some(cur_node) = nodes.get_mut(cur) {
                        cur_node.edges.push((b, next_id));
                    }
                    next_id
                };
            }
            if let Some(cur_node) = nodes.get_mut(cur) {
                cur_node.outputs.push(idx);
            }
        }
        for node in &mut nodes {
            node.edges.sort_unstable_by_key(|&(b, _)| b);
        }

        let mut queue = VecDeque::new();
        for (_, child) in nodes.first().map_or_default(|n| n.edges.clone()) {
            if let Some(c) = nodes.get_mut(child) {
                c.fail = 0;
            }
            queue.push_back(child);
        }
        while let Some(u) = queue.pop_front() {
            for (b, v) in nodes.get(u).map_or_default(|n| n.edges.clone()) {
                let mut f = nodes.get(u).map_or(0, |n| n.fail);
                let next_fail = loop {
                    if let Some(nf) = nodes.get(f).and_then(|n| Self::step_node(n, b)) {
                        break nf;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = nodes.get(f).map_or(0, |n| n.fail);
                };
                let fail_outputs = nodes.get(next_fail).map_or_default(|n| n.outputs.clone());
                if let Some(v_node) = nodes.get_mut(v) {
                    v_node.fail = next_fail;
                    for out_idx in fail_outputs {
                        if !v_node.outputs.contains(&out_idx) {
                            v_node.outputs.push(out_idx);
                        }
                    }
                }
                queue.push_back(v);
            }
        }
        Self {
            nodes,
            patterns_len: patterns.len(),
        }
    }

    #[inline]
    fn step_node(node: &Node, byte: u8) -> Option<usize> {
        node.edges
            .binary_search_by_key(&byte, |&(eb, _)| eb)
            .ok()
            .and_then(|pos| node.edges.get(pos).map(|&(_, target)| target))
    }

    pub fn is_empty(&self) -> bool {
        self.patterns_len == 0
    }

    pub fn scan_with<F>(&self, haystack: &[u8], pattern_lens: &[usize], mut on_match: F)
    where
        F: FnMut(AcMatch) -> bool,
    {
        if self.nodes.len() <= 1 || haystack.is_empty() {
            return;
        }
        let mut state = 0usize;
        for (i, &b) in haystack.iter().enumerate() {
            while state != 0 {
                let Some(cur_node) = self.nodes.get(state) else {
                    state = 0;
                    break;
                };
                if Self::step_node(cur_node, b).is_some() {
                    break;
                }
                state = cur_node.fail;
            }
            if let Some(next) = self.nodes.get(state).and_then(|n| Self::step_node(n, b)) {
                state = next;
            }
            if let Some(state_node) = self.nodes.get(state) {
                for &pat_idx in &state_node.outputs {
                    if let Some(&len) = pattern_lens.get(pat_idx)
                        && len > 0
                        && i + 1 >= len
                        && !on_match(AcMatch {
                            pattern_idx: pat_idx,
                            start: i + 1 - len,
                            end: i + 1,
                        })
                    {
                        return;
                    }
                }
            }
        }
    }
}

pub fn normalize_for_scan(input: &str, lowercase: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\0'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{00AD}'
            | '\u{034F}'
            | '\u{180E}'
            | '\u{E0000}'..='\u{E007F}' => {}
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                out.push(' ');
            }
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{201C}' | '\u{201D}' => out.push('"'),
            other if lowercase && other.is_ascii_uppercase() => {
                out.push(other.to_ascii_lowercase());
            }
            other if lowercase && !other.is_ascii() => out.extend(other.to_lowercase()),
            other => out.push(other),
        }
    }
    out
}

pub fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    !text
        .get(..start)
        .and_then(|s| s.chars().next_back())
        .is_some_and(is_word)
        && !text
            .get(end..)
            .and_then(|s| s.chars().next())
            .is_some_and(is_word)
}

fn is_prose_fence_lang(lang: &str) -> bool {
    matches!(
        lang.trim().to_ascii_lowercase().as_str(),
        "" | "text"
            | "txt"
            | "md"
            | "markdown"
            | "email"
            | "draft"
            | "pr"
            | "issue"
            | "prose"
            | "copy"
    )
}

pub fn extract_prose_segments(input: &str, keep_prose_fences: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let mut fence: Option<(char, usize, bool)> = None;
    for raw_line in input.split_inclusive('\n') {
        let trimmed = raw_line.trim_start();
        if let Some((fc, fl, skip_body)) = fence {
            if is_fence_close(trimmed, fc, fl) {
                fence = None;
                out.push('\n');
            } else if skip_body {
                for _ in 0..raw_line.len().min(4) {
                    out.push(' ');
                }
                if raw_line.ends_with('\n') {
                    out.push('\n');
                }
            } else {
                strip_inline_code_and_links_line(raw_line, &mut out);
            }
        } else if let Some((fc, fl, info)) = parse_fence_open(trimmed) {
            fence = Some((fc, fl, !(keep_prose_fences && is_prose_fence_lang(info))));
            out.push('\n');
        } else {
            strip_inline_code_and_links_line(raw_line, &mut out);
        }
    }
    out
}

pub fn extract_fenced_draft_blocks(input: &str) -> String {
    let mut out = String::new();
    let mut fence: Option<(char, usize, bool)> = None;
    for raw_line in input.split_inclusive('\n') {
        let trimmed = raw_line.trim_start();
        if let Some((fc, fl, is_draft)) = fence {
            if is_fence_close(trimmed, fc, fl) {
                fence = None;
                if is_draft {
                    out.push('\n');
                }
            } else if is_draft {
                out.push_str(raw_line);
            }
        } else if let Some((fc, fl, info)) = parse_fence_open(trimmed) {
            fence = Some((fc, fl, is_prose_fence_lang(info)));
        }
    }
    out
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next().filter(|&c| c == '`' || c == '~')?;
    let marker = u8::try_from(first).ok()?;
    let count = trimmed.bytes().take_while(|&b| b == marker).count();
    let rest = (count >= 3).then(|| trimmed.get(count..))??.trim();
    (!(first == '`' && rest.contains("```"))).then_some((first, count, rest))
}

fn is_fence_close(trimmed: &str, fc: char, min_len: usize) -> bool {
    let t = trimmed.trim();
    t.len() >= min_len && t.chars().all(|c| c == fc)
}

fn find_balanced_paren(s: &str, max_chars: usize) -> Option<usize> {
    let mut depth = 1i32;
    for (seen, (idx, ch)) in s.char_indices().enumerate() {
        if seen >= max_chars || ch == '\n' {
            return None;
        }
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn strip_inline_code_and_links_line(line: &str, out: &mut String) {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let Some(ch) = line.get(i..).and_then(|s| s.chars().next()) else {
            break;
        };
        if ch == '`' {
            let run_len = line
                .get(i..)
                .map_or(1, |s| s.bytes().take_while(|&b| b == b'`').count());
            let mut search_at = i + run_len;
            let mut closing_at = None;
            while search_at < bytes.len() {
                if bytes.get(search_at) == Some(&b'`') {
                    let close_run = line
                        .get(search_at..)
                        .map_or(1, |s| s.bytes().take_while(|&b| b == b'`').count());
                    if close_run == run_len {
                        closing_at = Some(search_at);
                        break;
                    }
                    search_at += close_run;
                } else {
                    search_at += 1;
                }
            }
            if let Some(close_idx) = closing_at {
                let span_end = close_idx + run_len;
                if let Some(span) = line.get(i..span_end) {
                    out.extend(span.chars().map(|sc| if sc == '\n' { '\n' } else { ' ' }));
                }
                i = span_end;
            } else {
                for _ in 0..run_len {
                    out.push('`');
                }
                i += run_len;
            }
            continue;
        }

        if ch == ']'
            && bytes.get(i + 1) == Some(&b'(')
            && let Some(after_open) = line.get(i + 2..)
            && let Some(close_rel) = find_balanced_paren(after_open, usize::MAX)
            && let Some(inner) = after_open.get(..close_rel)
            && looks_like_link_destination(inner)
        {
            out.push_str("] ");
            out.extend(std::iter::repeat_n(' ', inner.chars().count() + 1));
            i += 3 + close_rel;
            continue;
        }

        let rest = line.get(i..).unwrap_or("");
        if ["http://", "https://", "file:///"]
            .iter()
            .any(|p| rest.starts_with(p))
        {
            let url_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '>' | '"' | '\''))
                .unwrap_or(rest.len());
            out.push(' ');
            i += url_len;
            continue;
        }

        out.push(ch);
        i += ch.len_utf8();
    }
}

fn looks_like_link_destination(inner: &str) -> bool {
    let t = inner.trim();
    t.contains("://")
        || ["mailto:", "#", "/", "./", "../"]
            .iter()
            .any(|p| t.starts_with(p))
}

pub fn find_parenthetical_prose(prose: &str) -> Option<String> {
    let bytes = prose.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'('
            && !prose
                .get(..i)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| c.is_alphanumeric() || c == '_')
            && let Some(after) = prose.get(i + 1..)
            && let Some(close_rel) = find_balanced_paren(after, 240)
        {
            let trimmed = after.get(..close_rel).unwrap_or("").trim();
            let is_short_index = !trimmed.is_empty()
                && trimmed.len() <= 2
                && trimmed.chars().all(|c| c.is_ascii_alphanumeric());
            // Skip single-token technical tags like `(v7.2.2)`, `(2026)`, `(AGPL-3.0-only)`, `(100%)`, `(DSSE)`
            // and 2-word technical/date/standard labels containing digits like `(SOC 2)` or `(Dec 2026)`.
            let words: Vec<&str> = trimmed.split_whitespace().collect();
            let is_single_token_tag = words.len() <= 1;
            let is_short_numeric_label =
                words.len() == 2 && words.iter().any(|w| w.chars().any(|c| c.is_ascii_digit()));
            if !is_short_index && !is_single_token_tag && !is_short_numeric_label {
                return Some(format!(
                    "({})",
                    trimmed.chars().take(48).collect::<String>()
                ));
            }
            i += 2 + close_rel;
            continue;
        }
        i += prose
            .get(i..)
            .and_then(|s| s.chars().next())
            .map_or(1, char::len_utf8);
    }
    None
}

pub fn check_numeric_bound(
    text: &str,
    subject_terms: &[String],
    bound: f64,
    unit: &str,
    is_floor: bool,
) -> Option<String> {
    let norm = normalize_for_scan(text, true);
    let mut subject_spans = Vec::new();
    for term in subject_terms {
        let low = normalize_for_scan(term, true);
        if low.is_empty() {
            continue;
        }
        let mut off = 0usize;
        while let Some(pos) = norm.get(off..).and_then(|sub| sub.find(&low)) {
            let abs = off + pos;
            let end = abs + low.len();
            if is_word_boundary(&norm, abs, end) {
                subject_spans.push((abs, end));
            }
            off = end;
        }
    }
    if !subject_terms.is_empty() && subject_spans.is_empty() {
        return None;
    }

    let bytes = norm.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$'
            && let Some(tail_norm) = norm.get(i..)
            && let Some((raw_val, span_end, period)) = parse_currency_literal(tail_norm)
        {
            let near_subject = subject_terms.is_empty()
                || subject_spans.iter().any(|&(s, e)| {
                    (if i >= e {
                        i - e
                    } else {
                        s.saturating_sub(i + span_end)
                    }) <= 90
                });
            if near_subject {
                let effective = normalize_period_value(raw_val, period, unit);
                if (is_floor && effective < bound) || (!is_floor && effective > bound) {
                    return Some(norm.get(i..i + span_end).unwrap_or("").trim().to_string());
                }
            }
            i += span_end;
        } else {
            i += 1;
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PeriodUnit {
    Monthly,
    Annual,
    Unspec,
}

fn parse_currency_literal(s: &str) -> Option<(f64, usize, PeriodUnit)> {
    let rest = s.strip_prefix('$')?;
    let (mut num_len, mut digits) = (0usize, String::new());
    for (idx, ch) in rest.char_indices() {
        if ch.is_ascii_digit() {
            digits.push(ch);
            num_len = idx + 1;
        } else if ch == ',' && !digits.is_empty() {
            num_len = idx + 1;
        } else if ch == '.' && !digits.is_empty() && !digits.contains('.') {
            digits.push('.');
            num_len = idx + 1;
        } else {
            break;
        }
    }
    let base: f64 = (!digits.is_empty()).then(|| digits.parse().ok())??;
    let mut end = 1 + num_len;
    let after_num = s.get(end..).unwrap_or("");
    let mut mult = 1.0f64;
    if let Some(first) = after_num.chars().next()
        && after_num
            .get(first.len_utf8()..)
            .and_then(|tail| tail.chars().next())
            .is_none_or(|c| !c.is_ascii_alphabetic())
    {
        match first {
            'k' | 'K' => {
                mult = 1_000.0;
                end += 1;
            }
            'm' | 'M' => {
                mult = 1_000_000.0;
                end += 1;
            }
            _ => {}
        }
    }
    let tail = s.get(end..).unwrap_or("").trim_start();
    let ws = s.len().saturating_sub(tail.len()).saturating_sub(end);
    let (period, extra) = if let Some(m) = ["per month", "/month", "/mo"]
        .into_iter()
        .find(|p| tail.starts_with(p))
    {
        (PeriodUnit::Monthly, ws + m.len())
    } else if let Some(m) = ["per year", "/annual", "/year", "/yr"]
        .into_iter()
        .find(|p| tail.starts_with(p))
    {
        (PeriodUnit::Annual, ws + m.len())
    } else {
        (PeriodUnit::Unspec, 0)
    };
    Some((base * mult, (end + extra).min(s.len()), period))
}

fn normalize_period_value(val: f64, literal_period: PeriodUnit, rule_unit: &str) -> f64 {
    let u = rule_unit.to_ascii_lowercase();
    if (u.contains("yr") || u.contains("year") || u.contains("annual"))
        && literal_period == PeriodUnit::Monthly
    {
        val * 12.0
    } else if u.contains("mo") && literal_period == PeriodUnit::Annual {
        val / 12.0
    } else {
        val
    }
}

#[cfg(test)]
mod parenthetical_tests {
    use super::find_parenthetical_prose;

    #[test]
    fn skips_technical_tags_and_catches_prose_asides() {
        assert_eq!(find_parenthetical_prose("Vestige (v7.2.2) is live."), None);
        assert_eq!(
            find_parenthetical_prose("Licensed under (AGPL-3.0-only)."),
            None
        );
        assert_eq!(
            find_parenthetical_prose("Compliance for (SOC 2) and (Dec 2026)."),
            None
        );
        assert_eq!(
            find_parenthetical_prose("Benchmark suite (125 queries) passes."),
            None
        );
        assert_eq!(
            find_parenthetical_prose("Item (a) and empty () stay allowed."),
            None
        );
        assert_eq!(
            find_parenthetical_prose("Fast engine (very good) ships today."),
            Some("(very good)".to_string())
        );
        assert!(
            find_parenthetical_prose("Vestige runs locally (which is why it never leaks data).")
                .is_some()
        );
        assert!(
            find_parenthetical_prose(
                "License info (commercial and OEM licenses available for enterprises)."
            )
            .is_some()
        );
    }
}
