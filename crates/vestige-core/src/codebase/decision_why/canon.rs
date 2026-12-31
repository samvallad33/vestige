use super::{is_ascii_ident_byte, strip_invisible_format_chars};

pub(super) fn is_ident_only(token: &str) -> bool {
    !token.is_empty()
        && token
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$')
}

pub(super) fn contains_ident_bounded(haystack: &str, needle: &str) -> bool {
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    haystack.match_indices(needle).any(|(at, _)| {
        let before_ok = haystack
            .get(..at)
            .unwrap_or("")
            .chars()
            .next_back()
            .is_none_or(|c| !is_id(c));
        let after_ok = haystack
            .get(at + needle.len()..)
            .unwrap_or("")
            .chars()
            .next()
            .is_none_or(|c| !is_id(c));
        before_ok && after_ok
    })
}

/// Normalize whitespace around punctuation so `Box < [ u8 ; 32 ] >` and `Box<[u8; 32]>` match identically.
pub(super) fn canonicalize_code_spacing(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    let mut prev_was_ident = false;
    let mut pending_space = false;

    for ch in s.chars() {
        if ch.is_whitespace() {
            pending_space = true;
            continue;
        }
        let cur_is_ident = is_id(ch);
        if pending_space && prev_was_ident && cur_is_ident {
            out.push(' ');
        }
        out.push(ch);
        prev_was_ident = cur_is_ident;
        pending_space = false;
    }
    out
}

/// Strip single type annotations between an identifier and `=` (`NAME: u32 = 2` -> `NAME = 2`,
/// `MAX_RETRIES: number = 5` -> `MAX_RETRIES = 5`, `x: Option<u32> = None` -> `x = None`) while
/// leaving `::` paths, struct/object literals, function parameters, and `==`/`=>` untouched.
pub(super) fn strip_type_annotations_before_eq(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while let Some(&b) = bytes.get(i) {
        if b == b':'
            && (i == 0 || bytes.get(i - 1) != Some(&b':'))
            && bytes.get(i + 1) != Some(&b':')
            && out
                .iter()
                .rev()
                .find(|&&p| !p.is_ascii_whitespace())
                .is_some_and(|&p| is_ascii_ident_byte(p))
        {
            let mut j = i + 1;
            let mut depth = 0usize;
            let mut found_eq = None;
            while let Some(&c) = bytes.get(j) {
                match c {
                    b'<' | b'(' | b'[' => depth = depth.saturating_add(1),
                    b'>' | b')' | b']' => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                    }
                    b'=' if depth == 0 => {
                        let prev = bytes.get(j.saturating_sub(1)).copied();
                        let next = bytes.get(j + 1).copied();
                        if !matches!(prev, Some(b'!' | b'<' | b'>' | b'='))
                            && !matches!(next, Some(b'=' | b'>'))
                        {
                            found_eq = Some(j);
                        }
                        break;
                    }
                    b';' | b',' | b'{' | b'}' | b'\n' | b'\r' | b'?' if depth == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            if let Some(eq_idx) = found_eq {
                while out.last().is_some_and(u8::is_ascii_whitespace) {
                    out.pop();
                }
                i = eq_idx;
                continue;
            }
        }
        out.push(b);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_string())
}

pub(super) fn canonicalize_code_untyped(s: &str) -> String {
    canonicalize_code_spacing(&strip_type_annotations_before_eq(s))
}

fn is_file_path_or_ext(token: &str) -> bool {
    if token.contains(char::is_whitespace) {
        return false;
    }
    if token.contains('/') || token.contains('\\') {
        return true;
    }
    let lower = token.to_ascii_lowercase();
    lower.rsplit_once('.').is_some_and(|(_, ext)| {
        matches!(
            ext,
            "js" | "ts" | "tsx" | "jsx" | "rs" | "py" | "go" | "json" | "md" | "toml" | "yml" | "yaml" | "sh" | "ps1"
        )
    })
}

fn slice_rejected_clause(text: &str) -> &str {
    let lower = text.to_ascii_lowercase();
    let best = [" instead of ", " rather than "]
        .into_iter()
        .filter_map(|kw| lower.rfind(kw).map(|idx| idx + kw.len()))
        .max();
    best.and_then(|start| text.get(start..)).unwrap_or(text)
}

pub(super) fn contains_token_bounded(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let is_id = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '$';
    let check_before = needle.chars().next().is_some_and(is_id);
    let check_after = needle.chars().next_back().is_some_and(is_id);
    haystack.match_indices(needle).any(|(at, _)| {
        let before_ok = !check_before
            || haystack
                .get(..at)
                .unwrap_or("")
                .chars()
                .next_back()
                .is_none_or(|c| !is_id(c));
        let after_ok = !check_after
            || haystack
                .get(at + needle.len()..)
                .unwrap_or("")
                .chars()
                .next()
                .is_none_or(|c| !is_id(c));
        before_ok && after_ok
    })
}

pub(super) fn extract_backticked_tokens(text: &str) -> Vec<String> {
    let text = slice_rejected_clause(text);
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes.get(i) != Some(&b'`') {
            i += 1;
            continue;
        }
        let mut fence = 0usize;
        while bytes.get(i + fence) == Some(&b'`') {
            fence += 1;
        }
        let body_start = i + fence;
        let mut j = body_start;
        let mut close_at = None;
        while j < bytes.len() {
            if bytes.get(j) == Some(&b'`') {
                let mut run = 0usize;
                while bytes.get(j + run) == Some(&b'`') {
                    run += 1;
                }
                if run == fence {
                    close_at = Some(j);
                    break;
                }
                j += run;
                continue;
            }
            j += 1;
        }
        let Some(end) = close_at else {
            break;
        };
        if let Some(inside) = text.get(body_start..end) {
            let stripped = strip_invisible_format_chars(inside.trim());
            let candidate = stripped.trim();
            if (3..=96).contains(&candidate.len())
                && !candidate.chars().any(char::is_control)
                && !is_file_path_or_ext(candidate)
                && !out.iter().any(|existing| existing == candidate)
            {
                out.push(candidate.to_string());
            }
        }
        i = end + fence;
    }
    out
}
