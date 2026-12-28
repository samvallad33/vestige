use super::{Token, TokenKind};

pub(super) fn is_discarded_at(tokens: &[&Token], call_idx: usize) -> bool {
    // Walk backward within the current statement (stopping at `;` or `{` or `}`)
    // to check if this call is bound to `let _ = ...` or `_ = ...`.
    let mut cursor = call_idx;
    while cursor > 0 {
        cursor = cursor.saturating_sub(1);
        let Some(tok) = tokens.get(cursor).copied() else {
            break;
        };
        if is_punct(tok, ";") || is_punct(tok, "{") || is_punct(tok, "}") {
            break;
        }
        if is_punct(tok, "=")
            && cursor > 0
            && tokens
                .get(cursor.saturating_sub(1))
                .is_some_and(|prev| is_ident(prev, "_"))
        {
            return true;
        }
    }
    false
}

pub(super) fn body_contains_ident(tokens: &[&Token], target: &str) -> bool {
    tokens.iter().any(|t| is_ident(t, target))
}

pub(super) fn is_assert_macro_name(name: &str) -> bool {
    name.starts_with("assert")
        || name.starts_with("debug_assert")
        || name.starts_with("prop_assert")
}

pub(super) fn parse_outer_attribute<'a>(
    code: &[&'a Token],
    idx: usize,
) -> Option<(Vec<&'a Token>, usize)> {
    let first = code.get(idx).copied()?;
    let second = code.get(idx.saturating_add(1)).copied()?;
    if !is_punct(first, "#") || !is_punct(second, "[") {
        return None;
    }
    let close_idx = find_matching_delimiter(code, idx.saturating_add(1), "[", "]")?;
    let inner = code
        .get(idx.saturating_add(2)..close_idx)
        .map_or_default(<[&Token]>::to_vec);
    Some((inner, close_idx.saturating_add(1)))
}

pub(super) fn is_cfg_test_attr(attr_tokens: &[&Token]) -> bool {
    if !attr_tokens.first().is_some_and(|t| is_ident(t, "cfg")) {
        return false;
    }
    if attr_tokens.iter().any(|t| is_ident(t, "not")) {
        return false;
    }
    attr_tokens.iter().any(|t| is_ident(t, "test"))
}

pub(super) fn is_test_attr(attr_tokens: &[&Token]) -> bool {
    // Extract path before `(` or `=` (e.g. `test`, `tokio::test`, `core::prelude::v1::test`)
    let mut path_idents = Vec::new();
    for tok in attr_tokens {
        if is_punct(tok, "(") || is_punct(tok, "=") {
            break;
        }
        if let TokenKind::Ident(s) = &tok.kind {
            path_idents.push(s.as_str());
        } else if !is_punct(tok, "::") {
            return false;
        }
    }
    path_idents.last().copied() == Some("test")
}

pub(super) fn is_should_panic_attr(attr_tokens: &[&Token]) -> bool {
    attr_tokens
        .first()
        .is_some_and(|t| is_ident(t, "should_panic"))
}

pub(super) fn is_fn_qualifier(tok: &Token) -> bool {
    matches!(
        &tok.kind,
        TokenKind::Ident(s)
            if matches!(
                s.as_str(),
                "pub" | "async" | "const" | "unsafe" | "extern" | "default"
            )
    )
}

pub(super) fn find_matching_delimiter(
    code: &[&Token],
    open_idx: usize,
    open_sym: &str,
    close_sym: &str,
) -> Option<usize> {
    let mut depth = 0usize;
    let mut cursor = open_idx;
    while let Some(tok) = code.get(cursor).copied() {
        if is_punct(tok, open_sym) {
            depth = depth.saturating_add(1);
        } else if is_punct(tok, close_sym) {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                return Some(cursor);
            }
        }
        cursor = cursor.saturating_add(1);
    }
    None
}

pub(super) fn delimiter_pair(tok: &Token) -> Option<(&'static str, &'static str)> {
    match &tok.kind {
        TokenKind::Punct(s) => match s.as_str() {
            "(" => Some(("(", ")")),
            "[" => Some(("[", "]")),
            "{" => Some(("{", "}")),
            _ => None,
        },
        _ => None,
    }
}

pub(super) fn split_top_level_commas<'a>(tokens: &'a [&'a Token]) -> Vec<&'a [&'a Token]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        if is_open_delim(tok) {
            depth = depth.saturating_add(1);
        } else if is_close_delim(tok) {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && is_punct(tok, ",") {
            if let Some(slice) = tokens.get(start..idx) {
                parts.push(slice);
            }
            start = idx.saturating_add(1);
        }
    }
    if let Some(tail) = tokens.get(start..)
        && !tail.is_empty()
    {
        parts.push(tail);
    }
    parts
}

pub(super) fn split_top_level_eq<'a>(
    tokens: &'a [&'a Token],
) -> Option<(&'a [&'a Token], &'a [&'a Token])> {
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        if is_open_delim(tok) {
            depth = depth.saturating_add(1);
        } else if is_close_delim(tok) {
            depth = depth.saturating_sub(1);
        } else if depth == 0 && is_punct(tok, "==") {
            let lhs = strip_outer_parens(tokens.get(..idx)?);
            let rhs = strip_outer_parens(tokens.get(idx.saturating_add(1)..)?);
            return Some((lhs, rhs));
        }
    }
    None
}

pub(super) fn strip_outer_parens<'a>(mut tokens: &'a [&'a Token]) -> &'a [&'a Token] {
    while tokens.len() >= 2
        && tokens.first().is_some_and(|t| is_punct(t, "("))
        && find_matching_delimiter(tokens, 0, "(", ")") == Some(tokens.len().saturating_sub(1))
    {
        if let Some(inner) = tokens.get(1..tokens.len().saturating_sub(1)) {
            tokens = inner;
        } else {
            break;
        }
    }
    tokens
}

pub(super) fn render_tokens(tokens: &[&Token]) -> String {
    let mut out = String::new();
    for tok in tokens {
        match &tok.kind {
            TokenKind::Ident(s)
            | TokenKind::Number(s)
            | TokenKind::Punct(s)
            | TokenKind::CharLiteral(s)
            | TokenKind::Lifetime(s) => out.push_str(s),
            TokenKind::StringLiteral(s) => {
                out.push('"');
                out.push_str(s);
                out.push('"');
            }
            TokenKind::LineComment(_) | TokenKind::BlockComment(_) => {}
        }
    }
    out
}

pub(super) fn is_open_delim(tok: &Token) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if matches!(s.as_str(), "(" | "[" | "{"))
}

pub(super) fn is_close_delim(tok: &Token) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if matches!(s.as_str(), ")" | "]" | "}"))
}

pub(super) fn is_punct(tok: &Token, sym: &str) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if s == sym)
}

pub(super) fn is_ident(tok: &Token, target: &str) -> bool {
    matches!(&tok.kind, TokenKind::Ident(s) if s == target)
}
