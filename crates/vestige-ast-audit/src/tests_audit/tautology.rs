use super::{
    AstRule, Finding, Token, TokenKind, body_contains_ident, delimiter_pair,
    find_matching_delimiter, is_assert_macro_name, is_discarded_at, is_ident, is_punct,
    render_tokens, split_top_level_commas, split_top_level_eq, strip_outer_parens,
};

pub(super) fn scan_tautological_assertions(
    rel_path: &str,
    code: &[&Token],
    findings: &mut Vec<Finding>,
    tautology_lines: &mut Vec<usize>,
) {
    let mut idx = 0usize;
    while let Some(tok) = code.get(idx).copied() {
        if let TokenKind::Ident(name) = &tok.kind
            && is_assert_macro_name(name)
            && code
                .get(idx.saturating_add(1))
                .is_some_and(|t| is_punct(t, "!"))
            && let Some(open_tok) = code.get(idx.saturating_add(2)).copied()
            && let Some((open_sym, close_sym)) = delimiter_pair(open_tok)
            && let Some(close_idx) =
                find_matching_delimiter(code, idx.saturating_add(2), open_sym, close_sym)
        {
            let args_slice = code
                .get(idx.saturating_add(3)..close_idx)
                .unwrap_or_default();
            if let Some(reason) = check_tautological_macro(name, args_slice)
                && !tautology_lines.contains(&tok.line)
            {
                tautology_lines.push(tok.line);
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: tok.line,
                    rule: AstRule::Ast004SloppyTest,
                    detail: reason,
                });
            }
        }
        idx = idx.saturating_add(1);
    }
}

pub(super) fn check_tautological_macro(macro_name: &str, args_tokens: &[&Token]) -> Option<String> {
    let args = split_top_level_commas(args_tokens);
    let base = macro_name
        .strip_prefix("debug_")
        .or_else(|| macro_name.strip_prefix("prop_"))
        .unwrap_or(macro_name);

    match base {
        "assert" => {
            let first = strip_outer_parens(args.first().copied().unwrap_or_default());
            if first.len() == 1 && first.first().is_some_and(|t| is_ident(t, "true")) {
                return Some(format!("tautological assertion '{macro_name}!(true)'"));
            }
            if first.len() == 2
                && first.first().is_some_and(|t| is_punct(t, "!"))
                && first.get(1).is_some_and(|t| is_ident(t, "false"))
            {
                return Some(format!("tautological assertion '{macro_name}!(!false)'"));
            }
            if let Some((lhs, rhs)) = split_top_level_eq(first)
                && are_identical_pure_exprs(lhs, rhs)
            {
                let rendered = render_tokens(lhs);
                return Some(format!(
                    "tautological assertion '{macro_name}!({rendered} == {rendered})'"
                ));
            }
            None
        }
        "assert_eq" => {
            let lhs = strip_outer_parens(args.first().copied().unwrap_or_default());
            let rhs = strip_outer_parens(args.get(1).copied().unwrap_or_default());
            if are_identical_pure_exprs(lhs, rhs) {
                let rendered = render_tokens(lhs);
                return Some(format!(
                    "tautological assertion '{macro_name}!({rendered}, {rendered})'"
                ));
            }
            None
        }
        "assert_ne" => {
            let lhs = strip_outer_parens(args.first().copied().unwrap_or_default());
            let rhs = strip_outer_parens(args.get(1).copied().unwrap_or_default());
            if lhs.len() == 1
                && rhs.len() == 1
                && ((lhs.first().is_some_and(|t| is_ident(t, "true"))
                    && rhs.first().is_some_and(|t| is_ident(t, "false")))
                    || (lhs.first().is_some_and(|t| is_ident(t, "false"))
                        && rhs.first().is_some_and(|t| is_ident(t, "true"))))
            {
                return Some(format!(
                    "tautological assertion '{macro_name}!(true, false)'"
                ));
            }
            None
        }
        _ => None,
    }
}

pub(super) fn are_identical_pure_exprs(lhs: &[&Token], rhs: &[&Token]) -> bool {
    if lhs.is_empty() || lhs.len() != rhs.len() {
        return false;
    }
    for (a, b) in lhs.iter().zip(rhs.iter()) {
        if a.kind != b.kind {
            return false;
        }
        // Only treat pure literal / identifier / path / field / ref expressions as static tautologies.
        let is_pure_tok = match &a.kind {
            TokenKind::Ident(_)
            | TokenKind::Number(_)
            | TokenKind::StringLiteral(_)
            | TokenKind::CharLiteral(_) => true,
            TokenKind::Punct(p) => matches!(p.as_str(), "::" | "." | "&" | "-" | "+" | "!"),
            TokenKind::LineComment(_) | TokenKind::BlockComment(_) | TokenKind::Lifetime(_) => {
                false
            }
        };
        if !is_pure_tok {
            return false;
        }
    }
    true
}

pub(super) fn body_has_meaningful_verification(
    sig_tokens: &[&Token],
    body_tokens: &[&Token],
    tautology_lines: &[usize],
) -> bool {
    // 1. Direct non-tautological `assert*!` / `debug_assert*!` / `prop_assert*!` macro invocation.
    for (idx, tok) in body_tokens.iter().enumerate() {
        if let TokenKind::Ident(name) = &tok.kind
            && is_assert_macro_name(name)
            && body_tokens
                .get(idx.saturating_add(1))
                .is_some_and(|t| is_punct(t, "!"))
            && body_tokens
                .get(idx.saturating_add(2))
                .copied()
                .and_then(delimiter_pair)
                .is_some()
            && !tautology_lines.contains(&tok.line)
        {
            return true;
        }
    }

    // 2. Verified helper function/method call containing `assert`, `check`, `verify`, or `expect_`
    //    (not discarded via `let _ = ...`), or checked `.validate(...)`.
    for (idx, tok) in body_tokens.iter().enumerate() {
        if let TokenKind::Ident(name) = &tok.kind
            && body_tokens
                .get(idx.saturating_add(1))
                .is_some_and(|t| is_punct(t, "("))
        {
            let prev_is_fn_decl = idx > 0
                && body_tokens
                    .get(idx.saturating_sub(1))
                    .is_some_and(|p| is_ident(p, "fn"));
            if prev_is_fn_decl || is_discarded_at(body_tokens, idx) {
                continue;
            }
            let lower = name.to_ascii_lowercase();
            if lower.contains("assert")
                || lower.contains("check")
                || lower.contains("verify")
                || lower.contains("expect_")
            {
                return true;
            }
            if lower.contains("validate") && body_contains_ident(body_tokens, "panic") {
                return true;
            }
        }
    }

    // 3. Returns `Result<...>` with `?` AND an explicit conditional `Err(...)` failure check.
    let returns_result = sig_tokens.iter().any(|t| is_punct(t, "->"))
        && sig_tokens.iter().any(|t| is_ident(t, "Result"));
    let uses_try_op = body_tokens.iter().any(|t| is_punct(t, "?"));
    let has_explicit_err_branch = body_tokens.iter().enumerate().any(|(i, t)| {
        is_ident(t, "Err")
            && body_tokens
                .get(i.saturating_add(1))
                .is_some_and(|n| is_punct(n, "("))
    });
    returns_result && uses_try_op && has_explicit_err_branch
}
