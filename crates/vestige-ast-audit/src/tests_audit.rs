//! Rule AST-004: Anti-sloppy-test, anti-tautology, anti-mock-daemon, and
//! anti-`--control-plane` referee auditor over tokenized Rust AST streams.

use crate::lexer::{Token, TokenKind};
use crate::{AstRule, Finding};

const BANNED_ATTACHED_WELCOME: &str = concat!("vestige-attached", "/1");

const PROTECTED_3TOOL_AGENT_TESTS: &[&str] = &[
    "crates/vestige-mcp/tests/agent_3tool_wire_lifecycle_e2e.rs",
    "crates/vestige-mcp/tests/three_tool_surface_e2e.rs",
    "crates/vestige-mcp/tests/preinvocation_256_cliff_and_isolation.rs",
    "crates/vestige-mcp/tests/causal_walk_stdio.rs",
    "crates/vestige-mcp/tests/dedup_policy_stdio.rs",
    "crates/vestige-mcp/tests/retire_policy_stdio.rs",
    "crates/vestige-mcp/tests/secret_gate_stdio.rs",
    "crates/vestige-mcp/tests/unavailable_stdio.rs",
    "crates/vestige-mcp/tests/prove_stdio.rs",
];

/// Audits a tokenized Rust file for all AST-004 test integrity rules.
pub fn audit_rust_tests(
    rel_path: &str,
    is_integration_test_file: bool,
    tokens: &[Token],
    findings: &mut Vec<Finding>,
) {
    // Strip comments so token navigation sees pure code tokens with preserved line numbers.
    let code: Vec<&Token> = tokens
        .iter()
        .filter(|t| {
            !matches!(
                t.kind,
                TokenKind::LineComment(_) | TokenKind::BlockComment(_)
            )
        })
        .collect();

    // 1. Check mock-daemon IPC impersonation cheats in `crates/vestige-hook/tests/`
    //    and `crates/vestige-mcp/tests/` (except `attach_stdio.rs`).
    let in_hook_or_mcp_tests = rel_path.starts_with("crates/vestige-hook/tests/")
        || rel_path.starts_with("crates/vestige-mcp/tests/");
    let is_attach_stdio_exempt = rel_path == "crates/vestige-mcp/tests/attach_stdio.rs";
    if in_hook_or_mcp_tests && !is_attach_stdio_exempt {
        for tok in &code {
            if let TokenKind::StringLiteral(s) = &tok.kind
                && s.contains(BANNED_ATTACHED_WELCOME)
            {
                findings.push(Finding {
                    file: rel_path.to_string(),
                    line: tok.line,
                    rule: AstRule::Ast004SloppyTest,
                    detail: format!(
                        "mock-daemon IPC impersonation cheat ('{BANNED_ATTACHED_WELCOME}' raw socket response; spawn real vestige-mcp instead)"
                    ),
                });
            }
        }
    }

    // 2. Check unauthorized `--control-plane` cheating in protected 3-tool agent tests.
    if PROTECTED_3TOOL_AGENT_TESTS.contains(&rel_path) {
        for tok in &code {
            if let TokenKind::StringLiteral(s) = &tok.kind {
                let trimmed = s.trim();
                if trimmed == "--control-plane" || trimmed.starts_with("--control-plane=") {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: AstRule::Ast004SloppyTest,
                        detail: "unauthorized '--control-plane' flag in 3-tool coding-agent workflow test".to_string(),
                    });
                }
            }
        }
    }

    // 3. Audit test functions and tautological assertions across integration test files
    //    and inline `#[cfg(test)]` modules (plus any standalone `#[test]` functions).
    if is_integration_test_file {
        let mut tautology_lines = Vec::new();
        scan_tautological_assertions(rel_path, &code, findings, &mut tautology_lines);
        scan_test_functions_in_slice(rel_path, &code, &tautology_lines, findings);
    } else {
        // Scan inline `#[cfg(test)]` blocks for tautologies, and scan the whole file for `#[test]` fns.
        let mut tautology_lines = Vec::new();
        scan_cfg_test_tautologies(rel_path, &code, findings, &mut tautology_lines);
        scan_test_functions_in_slice(rel_path, &code, &tautology_lines, findings);
    }
}

fn scan_cfg_test_tautologies(
    rel_path: &str,
    code: &[&Token],
    findings: &mut Vec<Finding>,
    tautology_lines: &mut Vec<usize>,
) {
    let mut idx = 0usize;
    while idx < code.len() {
        if let Some((attr_tokens, next_idx)) = parse_outer_attribute(code, idx) {
            if is_cfg_test_attr(&attr_tokens) {
                // Find the item block `{ ... }` governed by `#[cfg(test)]`
                let mut cursor = next_idx;
                while let Some(tok) = code.get(cursor) {
                    if is_punct(tok, "{") {
                        if let Some(end_brace) = find_matching_delimiter(code, cursor, "{", "}") {
                            if let Some(inner) = code.get(cursor.saturating_add(1)..end_brace) {
                                scan_tautological_assertions(
                                    rel_path,
                                    inner,
                                    findings,
                                    tautology_lines,
                                );
                            }
                            idx = end_brace.saturating_add(1);
                            break;
                        }
                    } else if is_punct(tok, ";") {
                        idx = cursor.saturating_add(1);
                        break;
                    }
                    cursor = cursor.saturating_add(1);
                }
                if cursor >= code.len() {
                    break;
                }
                continue;
            }
            idx = next_idx;
            continue;
        }
        idx = idx.saturating_add(1);
    }
}

fn scan_test_functions_in_slice(
    rel_path: &str,
    code: &[&Token],
    existing_tautologies: &[usize],
    findings: &mut Vec<Finding>,
) {
    let mut idx = 0usize;
    let mut pending_is_test = false;
    let mut pending_should_panic = false;

    while let Some(tok) = code.get(idx).copied() {
        // Outer attribute `#[...]`
        if let Some((attr_tokens, next_idx)) = parse_outer_attribute(code, idx) {
            if is_test_attr(&attr_tokens) {
                pending_is_test = true;
            }
            if is_should_panic_attr(&attr_tokens) {
                pending_should_panic = true;
            }
            idx = next_idx;
            continue;
        }

        // Skip function qualifiers while attributes are pending
        if pending_is_test && is_fn_qualifier(tok) {
            idx = idx.saturating_add(1);
            // Skip `pub(crate)` parenthesized visibility or `extern "C"` ABI string
            if let Some(next_tok) = code.get(idx).copied() {
                if is_punct(next_tok, "(")
                    && let Some(close_idx) = find_matching_delimiter(code, idx, "(", ")")
                {
                    idx = close_idx.saturating_add(1);
                } else if matches!(next_tok.kind, TokenKind::StringLiteral(_)) {
                    idx = idx.saturating_add(1);
                }
            }
            continue;
        }

        // Match `fn <name>(...) ... { ... }`
        if is_ident(tok, "fn") {
            let fn_line = tok.line;
            let fn_name = code
                .get(idx.saturating_add(1))
                .and_then(|t| match &t.kind {
                    TokenKind::Ident(s) => Some(s.as_str()),
                    _ => None,
                })
                .unwrap_or("<anonymous>");

            // Locate parameter list `(...)`
            let mut cursor = idx.saturating_add(2);
            // Skip optional generic params `<...>`
            if code.get(cursor).is_some_and(|t| is_punct(t, "<"))
                && let Some(end_gen) = find_matching_delimiter(code, cursor, "<", ">")
            {
                cursor = end_gen.saturating_add(1);
            }

            if code.get(cursor).is_some_and(|t| is_punct(t, "("))
                && let Some(params_close) = find_matching_delimiter(code, cursor, "(", ")")
            {
                let after_params = params_close.saturating_add(1);
                // Collect header tokens (return type / where clause) up to function body `{`
                let mut body_open_opt = None;
                let mut scan = after_params;
                while let Some(ht) = code.get(scan).copied() {
                    if is_punct(ht, "{") {
                        body_open_opt = Some(scan);
                        break;
                    }
                    if is_punct(ht, ";") {
                        break;
                    }
                    scan = scan.saturating_add(1);
                }

                if let Some(body_open) = body_open_opt
                    && let Some(body_close) = find_matching_delimiter(code, body_open, "{", "}")
                {
                    if pending_is_test {
                        let sig_tokens = code.get(after_params..body_open).unwrap_or_default();
                        let body_tokens = code
                            .get(body_open.saturating_add(1)..body_close)
                            .unwrap_or_default();

                        let mut local_tautologies = existing_tautologies.to_vec();
                        scan_tautological_assertions(
                            rel_path,
                            body_tokens,
                            findings,
                            &mut local_tautologies,
                        );

                        if !pending_should_panic
                            && !body_has_meaningful_verification(
                                sig_tokens,
                                body_tokens,
                                &local_tautologies,
                            )
                        {
                            findings.push(Finding {
                                file: rel_path.to_string(),
                                line: fn_line,
                                rule: AstRule::Ast004SloppyTest,
                                detail: format!(
                                    "test function '{fn_name}' has zero assertions or verified checks"
                                ),
                            });
                        }
                    }

                    pending_is_test = false;
                    pending_should_panic = false;
                    idx = body_close.saturating_add(1);
                    continue;
                }
            }
        }

        // Recurse into nested `{ ... }` blocks (e.g., `mod tests { ... }`, `proptest! { ... }`)
        if is_punct(tok, "{")
            && let Some(close_brace) = find_matching_delimiter(code, idx, "{", "}")
        {
            if let Some(inner) = code.get(idx.saturating_add(1)..close_brace) {
                scan_test_functions_in_slice(rel_path, inner, existing_tautologies, findings);
            }
            pending_is_test = false;
            pending_should_panic = false;
            idx = close_brace.saturating_add(1);
            continue;
        }

        pending_is_test = false;
        pending_should_panic = false;
        idx = idx.saturating_add(1);
    }
}

fn scan_tautological_assertions(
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

fn check_tautological_macro(macro_name: &str, args_tokens: &[&Token]) -> Option<String> {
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

fn are_identical_pure_exprs(lhs: &[&Token], rhs: &[&Token]) -> bool {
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

fn body_has_meaningful_verification(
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

fn is_discarded_at(tokens: &[&Token], call_idx: usize) -> bool {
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

fn body_contains_ident(tokens: &[&Token], target: &str) -> bool {
    tokens.iter().any(|t| is_ident(t, target))
}

fn is_assert_macro_name(name: &str) -> bool {
    name.starts_with("assert")
        || name.starts_with("debug_assert")
        || name.starts_with("prop_assert")
}

fn parse_outer_attribute<'a>(code: &[&'a Token], idx: usize) -> Option<(Vec<&'a Token>, usize)> {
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

fn is_cfg_test_attr(attr_tokens: &[&Token]) -> bool {
    if !attr_tokens.first().is_some_and(|t| is_ident(t, "cfg")) {
        return false;
    }
    if attr_tokens.iter().any(|t| is_ident(t, "not")) {
        return false;
    }
    attr_tokens.iter().any(|t| is_ident(t, "test"))
}

fn is_test_attr(attr_tokens: &[&Token]) -> bool {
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

fn is_should_panic_attr(attr_tokens: &[&Token]) -> bool {
    attr_tokens
        .first()
        .is_some_and(|t| is_ident(t, "should_panic"))
}

fn is_fn_qualifier(tok: &Token) -> bool {
    matches!(
        &tok.kind,
        TokenKind::Ident(s)
            if matches!(
                s.as_str(),
                "pub" | "async" | "const" | "unsafe" | "extern" | "default"
            )
    )
}

fn find_matching_delimiter(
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

fn delimiter_pair(tok: &Token) -> Option<(&'static str, &'static str)> {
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

fn split_top_level_commas<'a>(tokens: &'a [&'a Token]) -> Vec<&'a [&'a Token]> {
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

fn split_top_level_eq<'a>(tokens: &'a [&'a Token]) -> Option<(&'a [&'a Token], &'a [&'a Token])> {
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

fn strip_outer_parens<'a>(mut tokens: &'a [&'a Token]) -> &'a [&'a Token] {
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

fn render_tokens(tokens: &[&Token]) -> String {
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

fn is_open_delim(tok: &Token) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if matches!(s.as_str(), "(" | "[" | "{"))
}

fn is_close_delim(tok: &Token) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if matches!(s.as_str(), ")" | "]" | "}"))
}

fn is_punct(tok: &Token, sym: &str) -> bool {
    matches!(&tok.kind, TokenKind::Punct(s) if s == sym)
}

fn is_ident(tok: &Token, target: &str) -> bool {
    matches!(&tok.kind, TokenKind::Ident(s) if s == target)
}
