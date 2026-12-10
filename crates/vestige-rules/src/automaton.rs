//! Pure-Rust zero-dependency Aho-Corasick multi-pattern automaton, text normalizer,
//! code-block/Markdown-link prose extractor, and structural predicate evaluators.

use std::collections::VecDeque;

/// Byte-level Aho-Corasick multi-pattern automaton for single-pass `O(L)` scanning.
#[derive(Debug, Clone)]
pub struct AhoCorasick {
    nodes: Vec<Node>,
    patterns_len: usize,
}

#[derive(Debug, Clone, Default)]
struct Node {
    /// Small sorted edge list; alphabet transitions per state remain compact.
    edges: Vec<(u8, usize)>,
    fail: usize,
    outputs: Vec<usize>,
}

/// Raw pattern match span produced by `AhoCorasick::find_all`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AcMatch {
    pub pattern_idx: usize,
    pub start: usize,
    pub end: usize,
}

impl AhoCorasick {
    /// Builds a trie + BFS failure-link automaton in `O(sum(|pattern|))` time.
    pub fn build(patterns: &[&[u8]]) -> Self {
        let mut nodes = vec![Node::default()];

        for (idx, pat) in patterns.iter().enumerate() {
            if pat.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in *pat {
                let found_next = nodes.get(cur).and_then(|n| {
                    n.edges
                        .iter()
                        .find(|&&(eb, _)| eb == b)
                        .map(|&(_, next)| next)
                });
                cur = if let Some(next_id) = found_next {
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

        // Compute failure links via BFS from root.
        let mut queue = VecDeque::new();
        let root_edges = nodes.first().map_or_default(|n| n.edges.clone());
        for (_, child) in root_edges {
            if let Some(child_node) = nodes.get_mut(child) {
                child_node.fail = 0;
            }
            queue.push_back(child);
        }

        while let Some(u) = queue.pop_front() {
            let edges = nodes.get(u).map_or_default(|n| n.edges.clone());
            for (b, v) in edges {
                let mut f = nodes.get(u).map_or(0, |n| n.fail);
                let next_fail = loop {
                    if let Some(node_f) = nodes.get(f)
                        && let Some(next_f) = Self::step_node(node_f, b)
                    {
                        break next_f;
                    }
                    if f == 0 {
                        break 0;
                    }
                    f = nodes.get(f).map_or(0, |n| n.fail);
                };
                if let Some(v_node) = nodes.get_mut(v) {
                    v_node.fail = next_fail;
                }
                let fail_outputs = nodes.get(next_fail).map_or_default(|n| n.outputs.clone());
                if let Some(v_node) = nodes.get_mut(v) {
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

    /// Scans `haystack` in one `O(L)` pass, invoking `on_match` with byte spans.
    /// Returning `false` from `on_match` stops scanning early if desired.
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
            if let Some(cur_node) = self.nodes.get(state)
                && let Some(next) = Self::step_node(cur_node, b)
            {
                state = next;
            }
            if let Some(state_node) = self.nodes.get(state) {
                for &pat_idx in &state_node.outputs {
                    let Some(&len) = pattern_lens.get(pat_idx) else {
                        continue;
                    };
                    if len == 0 || i + 1 < len {
                        continue;
                    }
                    let start = i + 1 - len;
                    if !on_match(AcMatch {
                        pattern_idx: pat_idx,
                        start,
                        end: i + 1,
                    }) {
                        return;
                    }
                }
            }
        }
    }
}

/// Strips zero-width evasion characters and normalizes Unicode whitespace and curly quotes
/// while keeping punctuation such as em-dash and en-dash intact.
pub fn normalize_for_scan(input: &str, lowercase: bool) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            // Zero-width and invisible smuggling formatters
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{200E}' | '\u{200F}' | '\u{2060}'
            | '\u{FEFF}' | '\u{00AD}' | '\u{034F}' | '\u{180E}' => {}
            // Exotic spaces collapsed to ASCII space
            '\u{00A0}' | '\u{2000}'..='\u{200A}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                out.push(' ');
            }
            // Smart quotes mapped to ASCII equivalents
            '\u{2018}' | '\u{2019}' => out.push('\''),
            '\u{201C}' | '\u{201D}' => out.push('"'),
            other => {
                if lowercase && other.is_ascii_uppercase() {
                    out.push(other.to_ascii_lowercase());
                } else if lowercase && !other.is_ascii() {
                    for lc in other.to_lowercase() {
                        out.push(lc);
                    }
                } else {
                    out.push(other);
                }
            }
        }
    }
    out
}

/// Checks whether a byte range `[start, end)` falls on ASCII/Unicode word boundaries.
pub fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = text
        .get(..start)
        .and_then(|s| s.chars().next_back())
        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
    let after_ok = text
        .get(end..)
        .and_then(|s| s.chars().next())
        .is_none_or(|c| !c.is_alphanumeric() && c != '_');
    before_ok && after_ok
}

fn is_prose_fence_lang(lang: &str) -> bool {
    let trimmed = lang.trim().to_ascii_lowercase();
    matches!(
        trimmed.as_str(),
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

/// Replaces fenced code blocks, inline backtick spans, and Markdown link `(url)` targets
/// with spaces so code identifiers, shell flags, and clickable file links never cause false positives.
/// When `keep_prose_fences` is true, fenced blocks annotated as markdown/text/draft are preserved.
pub fn extract_prose_segments(input: &str, keep_prose_fences: bool) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_fence = false;
    let mut fence_char = '`';
    let mut fence_len = 0usize;
    let mut skip_fence_body = true;

    for raw_line in input.split_inclusive('\n') {
        let trimmed = raw_line.trim_start();
        if !in_fence {
            if let Some((fc, fl, info)) = parse_fence_open(trimmed) {
                in_fence = true;
                fence_char = fc;
                fence_len = fl;
                skip_fence_body = !(keep_prose_fences && is_prose_fence_lang(info));
                out.push('\n');
                continue;
            }
            strip_inline_code_and_links_line(raw_line, &mut out);
        } else if is_fence_close(trimmed, fence_char, fence_len) {
            in_fence = false;
            out.push('\n');
        } else if skip_fence_body {
            for _ in 0..raw_line.len().min(4) {
                out.push(' ');
            }
            if raw_line.ends_with('\n') {
                out.push('\n');
            }
        } else {
            strip_inline_code_and_links_line(raw_line, &mut out);
        }
    }
    out
}

/// Extracts only the contents of prose/draft fenced blocks (`markdown`, `text`, `draft`, `email`, etc.).
pub fn extract_fenced_draft_blocks(input: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    let mut fence_char = '`';
    let mut fence_len = 0usize;
    let mut is_draft_fence = false;

    for raw_line in input.split_inclusive('\n') {
        let trimmed = raw_line.trim_start();
        if !in_fence {
            if let Some((fc, fl, info)) = parse_fence_open(trimmed) {
                in_fence = true;
                fence_char = fc;
                fence_len = fl;
                is_draft_fence = is_prose_fence_lang(info);
            }
        } else if is_fence_close(trimmed, fence_char, fence_len) {
            in_fence = false;
            if is_draft_fence {
                out.push('\n');
            }
        } else if is_draft_fence {
            out.push_str(raw_line);
        }
    }
    out
}

fn parse_fence_open(trimmed: &str) -> Option<(char, usize, &str)> {
    let first = trimmed.chars().next()?;
    let marker_byte = match first {
        '`' => b'`',
        '~' => b'~',
        _ => return None,
    };
    let count = trimmed.bytes().take_while(|&b| b == marker_byte).count();
    if count < 3 {
        return None;
    }
    let rest = trimmed.get(count..)?.trim();
    // Same-line inline backticks like ```code``` are not block fences
    if first == '`' && rest.contains("```") {
        return None;
    }
    Some((first, count, rest))
}

fn is_fence_close(trimmed: &str, fc: char, min_len: usize) -> bool {
    let trimmed_end = trimmed.trim();
    if trimmed_end.len() < min_len {
        return false;
    }
    trimmed_end.chars().all(|c| c == fc)
}

fn strip_inline_code_and_links_line(line: &str, out: &mut String) {
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let Some(ch) = line.get(i..).and_then(|s| s.chars().next()) else {
            break;
        };
        let clen = ch.len_utf8();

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
                    for sc in span.chars() {
                        out.push(if sc == '\n' { '\n' } else { ' ' });
                    }
                }
                i = span_end;
                continue;
            }
            for _ in 0..run_len {
                out.push('`');
            }
            i += run_len;
            continue;
        }

        // Mask Markdown link URLs `[label](dest)` (including `file:///...` / `https://...`)
        if ch == ']'
            && bytes.get(i + 1) == Some(&b'(')
            && let Some(after_open) = line.get(i + 2..)
            && let Some(close_rel) = find_link_close(after_open)
            && let Some(inner) = after_open.get(..close_rel)
            && looks_like_link_destination(inner)
        {
            out.push(']');
            out.push(' ');
            out.push_str(&" ".repeat(inner.chars().count()));
            out.push(' ');
            i = i + 2 + close_rel + 1;
            continue;
        }

        // Mask bare URLs `http://...`, `https://...`, `file:///...`
        let rest = line.get(i..).unwrap_or("");
        if rest.starts_with("http://")
            || rest.starts_with("https://")
            || rest.starts_with("file:///")
        {
            let url_len = rest
                .find(|c: char| c.is_whitespace() || matches!(c, '>' | '"' | '\''))
                .unwrap_or(rest.len());
            out.push(' ');
            i += url_len;
            continue;
        }

        out.push(ch);
        i += clen;
    }
}

fn find_link_close(s: &str) -> Option<usize> {
    let mut depth = 1i32;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(idx);
                }
            }
            '\n' => return None,
            _ => {}
        }
    }
    None
}

fn looks_like_link_destination(inner: &str) -> bool {
    let t = inner.trim();
    t.starts_with("http://")
        || t.starts_with("https://")
        || t.starts_with("file://")
        || t.starts_with("mailto:")
        || t.starts_with('#')
        || t.starts_with('/')
        || t.starts_with("./")
        || t.starts_with("../")
        || t.contains("://")
}

/// Finds prose parenthetical expressions such as `(extra aside)` or `()` while skipping
/// identifier-attached function calls (`foo(arg)`), code spans, and Markdown links.
pub fn find_parenthetical_prose(prose: &str) -> Option<String> {
    let mut i = 0usize;
    let bytes = prose.as_bytes();
    while let Some(&b) = bytes.get(i) {
        if b == b'(' {
            let prev_char = prose.get(..i).and_then(|s| s.chars().next_back());
            let attached_to_ident = prev_char.is_some_and(|c| c.is_alphanumeric() || c == '_');
            if !attached_to_ident
                && let Some(after) = prose.get(i + 1..)
                && let Some(close_rel) = find_balanced_paren_same_para(after)
            {
                let inner = after.get(..close_rel).unwrap_or("");
                let trimmed = inner.trim();
                let is_short_index = !trimmed.is_empty()
                    && trimmed.len() <= 2
                    && trimmed.chars().all(|c| c.is_ascii_alphanumeric());
                if !is_short_index {
                    let snippet = format!("({})", trimmed.chars().take(48).collect::<String>());
                    return Some(snippet);
                }
                i = i + 1 + close_rel + 1;
                continue;
            }
        }
        let ch = prose.get(i..).and_then(|s| s.chars().next()).unwrap_or(' ');
        i += ch.len_utf8();
    }
    None
}

fn find_balanced_paren_same_para(s: &str) -> Option<usize> {
    let mut depth = 1i32;
    let mut chars_seen = 0usize;
    for (idx, ch) in s.char_indices() {
        chars_seen += 1;
        if chars_seen > 240 {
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
            '\n' => return None,
            _ => {}
        }
    }
    None
}

/// Finds currency/numeric violations against a `min_value` floor or `max_value` ceiling
/// when a numeric literal sits within `+/- 90` chars of any subject term.
pub fn check_numeric_bound(
    text: &str,
    subject_terms: &[String],
    bound: f64,
    unit: &str,
    is_floor: bool,
) -> Option<String> {
    let norm = normalize_for_scan(text, true);
    let has_subject = subject_terms.is_empty()
        || subject_terms
            .iter()
            .any(|term| !term.is_empty() && norm.contains(&term.to_ascii_lowercase()));
    if !has_subject {
        return None;
    }

    // Collect subject byte positions so numbers must appear in the same context window.
    let mut subject_spans = Vec::new();
    for term in subject_terms {
        let low = term.to_ascii_lowercase();
        if low.is_empty() {
            continue;
        }
        let mut off = 0usize;
        while let Some(sub) = norm.get(off..)
            && let Some(pos) = sub.find(&low)
        {
            let abs = off + pos;
            subject_spans.push((abs, abs + low.len()));
            off = abs + low.len();
        }
    }

    let bytes = norm.as_bytes();
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b'$'
            && let Some(tail_norm) = norm.get(i..)
            && let Some((raw_val, span_end, period_suffix)) = parse_currency_literal(tail_norm)
        {
            let near_subject = subject_terms.is_empty()
                || subject_spans.iter().any(|&(s, e)| {
                    let dist = if i >= e {
                        i - e
                    } else {
                        s.saturating_sub(i + span_end)
                    };
                    dist <= 90
                });
            if near_subject {
                let effective_val = normalize_period_value(raw_val, period_suffix, unit);
                let snippet = norm.get(i..i + span_end).unwrap_or("").trim().to_string();
                if is_floor && effective_val < bound {
                    return Some(snippet);
                }
                if !is_floor && effective_val > bound {
                    return Some(snippet);
                }
            }
            i += span_end;
            continue;
        }
        i += 1;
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
    let mut num_len = 0usize;
    let mut digits = String::new();
    let mut saw_digit = false;
    for (idx, ch) in rest.char_indices() {
        if ch.is_ascii_digit() {
            saw_digit = true;
            digits.push(ch);
            num_len = idx + 1;
        } else if ch == ',' && saw_digit {
            num_len = idx + 1;
        } else if ch == '.' && saw_digit && !digits.contains('.') {
            digits.push('.');
            num_len = idx + 1;
        } else {
            break;
        }
    }
    if !saw_digit {
        return None;
    }
    let base: f64 = digits.parse().ok()?;
    let mut end = 1 + num_len;
    let after_num = s.get(end..).unwrap_or("");
    let mut mult = 1.0f64;
    if let Some(first) = after_num.chars().next() {
        let next_ok = after_num
            .get(first.len_utf8()..)
            .and_then(|tail| tail.chars().next())
            .is_none_or(|c| !c.is_ascii_alphabetic());
        if next_ok {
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
    }
    let tail = s.get(end..).unwrap_or("").trim_start();
    let ws_between = s.len().saturating_sub(tail.len()).saturating_sub(end);
    let (period, extra_advance) = if let Some(m) = ["per month", "/month", "/mo"]
        .into_iter()
        .find(|pat| tail.starts_with(pat))
    {
        (PeriodUnit::Monthly, ws_between + m.len())
    } else if let Some(m) = ["per year", "/annual", "/year", "/yr"]
        .into_iter()
        .find(|pat| tail.starts_with(pat))
    {
        (PeriodUnit::Annual, ws_between + m.len())
    } else {
        (PeriodUnit::Unspec, 0)
    };
    Some((base * mult, (end + extra_advance).min(s.len()), period))
}

fn normalize_period_value(val: f64, literal_period: PeriodUnit, rule_unit: &str) -> f64 {
    let u = rule_unit.to_ascii_lowercase();
    let target_yr = u.contains("yr") || u.contains("year") || u.contains("annual");
    let target_mo = u.contains("mo") || u.contains("month");
    if target_yr && literal_period == PeriodUnit::Monthly {
        val * 12.0
    } else if target_mo && literal_period == PeriodUnit::Annual {
        val / 12.0
    } else {
        val
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_currency_literal_tracks_exact_end_offset_with_whitespace_and_periods() {
        assert_eq!(
            parse_currency_literal("$2,000 per month"),
            Some((2_000.0, 16, PeriodUnit::Monthly))
        );
        assert_eq!(
            parse_currency_literal("$500/mo"),
            Some((500.0, 7, PeriodUnit::Monthly))
        );
        assert_eq!(
            parse_currency_literal("$100k per year"),
            Some((100_000.0, 14, PeriodUnit::Annual))
        );
        assert_eq!(
            parse_currency_literal("$100k/yr"),
            Some((100_000.0, 8, PeriodUnit::Annual))
        );
    }

    #[test]
    fn normalize_period_value_converts_annual_and_monthly_units() {
        assert!(
            (normalize_period_value(1_000.0, PeriodUnit::Monthly, "usd/yr") - 12_000.0).abs()
                < 1e-6
        );
        assert!(
            (normalize_period_value(1_000.0, PeriodUnit::Monthly, "usd/year") - 12_000.0).abs()
                < 1e-6
        );
        assert!(
            (normalize_period_value(1_000.0, PeriodUnit::Monthly, "usd/annual") - 12_000.0).abs()
                < 1e-6
        );
        assert!(
            (normalize_period_value(25_000.0, PeriodUnit::Annual, "usd/mo") - (25_000.0 / 12.0))
                .abs()
                < 1e-6
        );
        assert!(
            (normalize_period_value(25_000.0, PeriodUnit::Annual, "usd/month") - (25_000.0 / 12.0))
                .abs()
                < 1e-6
        );
        assert!(
            (normalize_period_value(25_000.0, PeriodUnit::Annual, "usd") - 25_000.0).abs() < 1e-6
        );
        assert!(
            (normalize_period_value(12_000.0, PeriodUnit::Annual, "usd/yr") - 12_000.0).abs()
                < 1e-6
        );
    }
}
