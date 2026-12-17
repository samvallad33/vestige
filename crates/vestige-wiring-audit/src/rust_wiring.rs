//! Rule WIRE-003: Zero fake no-op self-loops and zero placeholder inputs in
//! production `crates/*/src/**/*.rs`.

use crate::lexer::{Token, TokenKind, lex_rust_code};
use crate::{Finding, WiringRule};

pub fn audit_rust_production_source(rel_path: &str, src: &str, findings: &mut Vec<Finding>) {
    let tokens = lex_rust_code(src);
    // Exclude inline `#[cfg(test)]` modules so only production `src/` tokens are audited.
    let prod_tokens = strip_cfg_test_items(&tokens);
    let refs: Vec<&Token> = prod_tokens.iter().collect();

    // 1 & 2. Recursively audit `{ ... }` blocks for `push_frame` + `let _ = ...pop_frame()`
    //        and discarded `.is_satisfiable(...)`.
    audit_blocks_recursively(rel_path, &refs, findings);

    // 3. Audit `CognitiveSuiteInput { ... }` struct instantiations for literal zero placeholders.
    audit_cognitive_suite_inputs(rel_path, &refs, findings);
}

fn strip_cfg_test_items(tokens: &[Token]) -> Vec<Token> {
    let refs: Vec<&Token> = tokens.iter().collect();
    let mut out = Vec::with_capacity(tokens.len());
    let mut idx = 0usize;

    while let Some(tok) = refs.get(idx).copied() {
        if let Some((attr_inner, after_attr)) = parse_outer_attribute(&refs, idx)
            && is_cfg_test_attr(&attr_inner)
        {
            // Skip the entire item attached to `#[cfg(test)]`
            let mut cursor = after_attr;
            while let Some(it) = refs.get(cursor).copied() {
                if is_punct(it, "{")
                    && let Some(end_brace) = find_matching_delimiter(&refs, cursor, "{", "}")
                {
                    idx = end_brace.saturating_add(1);
                    break;
                }
                if is_punct(it, ";") {
                    idx = cursor.saturating_add(1);
                    break;
                }
                cursor = cursor.saturating_add(1);
            }
            if cursor >= refs.len() {
                break;
            }
            continue;
        }
        out.push(tok.clone());
        idx = idx.saturating_add(1);
    }

    out
}

fn audit_blocks_recursively(rel_path: &str, tokens: &[&Token], findings: &mut Vec<Finding>) {
    let mut idx = 0usize;
    while let Some(tok) = tokens.get(idx).copied() {
        if is_punct(tok, "{")
            && let Some(close_idx) = find_matching_delimiter(tokens, idx, "{", "}")
        {
            let inner = tokens
                .get(idx.saturating_add(1)..close_idx)
                .unwrap_or_default();
            audit_single_block(rel_path, inner, findings);
            audit_blocks_recursively(rel_path, inner, findings);
            idx = close_idx.saturating_add(1);
            continue;
        }
        idx = idx.saturating_add(1);
    }
}

fn audit_single_block(rel_path: &str, block_tokens: &[&Token], findings: &mut Vec<Finding>) {
    let statements = split_block_statements(block_tokens);

    for (stmt_idx, stmt) in statements.iter().enumerate() {
        // Trap B: Calling `.is_satisfiable(` and discarding return value via `let _ = ...is_satisfiable(`
        if let Some(sat_line) = find_discarded_is_satisfiable(stmt) {
            findings.push(Finding {
                file: rel_path.to_string(),
                line: sat_line,
                rule: WiringRule::Wire003FakeNoOpWiring,
                detail: "fake wiring no-op: discarding '.is_satisfiable(...)' result via 'let _ ='"
                    .to_string(),
            });
        }

        // Trap A: `push_frame` followed within 3 statements in the same block by `let _ = ...pop_frame()`
        if let Some(push_line) = find_call_line(stmt, "push_frame") {
            let max_follow = stmt_idx
                .saturating_add(3)
                .min(statements.len().saturating_sub(1));
            for follow_idx in (stmt_idx.saturating_add(1))..=max_follow {
                if let Some(follow_stmt) = statements.get(follow_idx)
                    && let Some(pop_line) = find_discarded_pop_frame(follow_stmt)
                {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: pop_line,
                        rule: WiringRule::Wire003FakeNoOpWiring,
                        detail: format!(
                            "fake wiring self-loop: 'push_frame' (line {push_line}) followed immediately by discarded 'pop_frame()'"
                        ),
                    });
                }
            }
        }
    }
}

fn split_block_statements<'a>(block_tokens: &'a [&'a Token]) -> Vec<&'a [&'a Token]> {
    let mut stmts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut idx = 0usize;

    while let Some(tok) = block_tokens.get(idx).copied() {
        if is_open_delim(tok) {
            depth = depth.saturating_add(1);
        } else if is_close_delim(tok) {
            depth = depth.saturating_sub(1);
            // A top-level `{ ... }` control-flow block without trailing `;` ends a statement
            // when it belongs to `if`, `while`, `for`, `loop`, `match`, or bare block.
            if depth == 0
                && is_punct(tok, "}")
                && block_tokens
                    .get(start)
                    .is_some_and(|first| !is_ident(first, "let"))
            {
                if let Some(slice) = block_tokens.get(start..=idx)
                    && !slice.is_empty()
                {
                    stmts.push(slice);
                }
                start = idx.saturating_add(1);
            }
        } else if depth == 0 && is_punct(tok, ";") {
            if let Some(slice) = block_tokens.get(start..=idx)
                && !slice.is_empty()
            {
                stmts.push(slice);
            }
            start = idx.saturating_add(1);
        }
        idx = idx.saturating_add(1);
    }

    if let Some(tail) = block_tokens.get(start..)
        && !tail.is_empty()
    {
        stmts.push(tail);
    }
    stmts
}

fn find_call_line(stmt: &[&Token], fn_name: &str) -> Option<usize> {
    for (idx, tok) in stmt.iter().enumerate() {
        // Only check top-level of this statement (don't match inside nested `{ ... }` sub-blocks,
        // which are audited in their own `audit_single_block` call).
        if is_punct(tok, "{") {
            break;
        }
        if is_ident(tok, fn_name)
            && stmt
                .get(idx.saturating_add(1))
                .is_some_and(|next| is_punct(next, "("))
        {
            return Some(tok.line);
        }
    }
    None
}

fn is_discard_binding_stmt(stmt: &[&Token]) -> bool {
    // Matches `let _ = ...`, `let _: T = ...`, or `_ = ...` or `drop(...)` / `std::mem::drop(...)`
    if stmt.first().is_some_and(|t| is_ident(t, "let"))
        && stmt.get(1).is_some_and(|t| is_ident(t, "_"))
    {
        return stmt.iter().any(|t| is_punct(t, "="));
    }
    if stmt.first().is_some_and(|t| is_ident(t, "_"))
        && stmt.get(1).is_some_and(|t| is_punct(t, "="))
    {
        return true;
    }
    if stmt.iter().enumerate().any(|(i, t)| {
        is_ident(t, "drop")
            && stmt
                .get(i.saturating_add(1))
                .is_some_and(|n| is_punct(n, "("))
    }) {
        return true;
    }
    false
}

fn find_discarded_pop_frame(stmt: &[&Token]) -> Option<usize> {
    let pop_line = find_call_line(stmt, "pop_frame")?;
    if is_discard_binding_stmt(stmt) {
        return Some(pop_line);
    }
    // Also catch bare `<ring>.pop_frame();` statement without `let` binding
    let starts_with_let_or_return = stmt
        .first()
        .is_some_and(|t| is_ident(t, "let") || is_ident(t, "return"));
    let has_assign = stmt.iter().any(|t| is_punct(t, "="));
    let ends_with_semi = stmt.last().is_some_and(|t| is_punct(t, ";"));
    if !starts_with_let_or_return && !has_assign && ends_with_semi {
        // Ensure `pop_frame()` result isn't chained into `.is_some()` / `.unwrap()` / `?`
        for (idx, tok) in stmt.iter().enumerate() {
            if is_ident(tok, "pop_frame")
                && stmt
                    .get(idx.saturating_add(1))
                    .is_some_and(|n| is_punct(n, "("))
                && let Some(close_paren) =
                    find_matching_delimiter(stmt, idx.saturating_add(1), "(", ")")
                && stmt
                    .get(close_paren.saturating_add(1))
                    .is_some_and(|after| is_punct(after, ";"))
            {
                return Some(pop_line);
            }
        }
    }
    None
}

fn find_discarded_is_satisfiable(stmt: &[&Token]) -> Option<usize> {
    if !is_discard_binding_stmt(stmt) {
        return None;
    }
    for (idx, tok) in stmt.iter().enumerate() {
        if is_punct(tok, "{") {
            break;
        }
        if is_ident(tok, "is_satisfiable")
            && idx > 0
            && stmt
                .get(idx.saturating_sub(1))
                .is_some_and(|prev| is_punct(prev, ".") || is_punct(prev, "::"))
            && stmt
                .get(idx.saturating_add(1))
                .is_some_and(|next| is_punct(next, "("))
        {
            return Some(tok.line);
        }
    }
    None
}

fn audit_cognitive_suite_inputs(rel_path: &str, tokens: &[&Token], findings: &mut Vec<Finding>) {
    let mut idx = 0usize;
    while let Some(tok) = tokens.get(idx).copied() {
        if is_ident(tok, "CognitiveSuiteInput")
            && tokens
                .get(idx.saturating_add(1))
                .is_some_and(|next| is_punct(next, "{"))
            && let Some(close_brace) =
                find_matching_delimiter(tokens, idx.saturating_add(1), "{", "}")
        {
            // Verify this is a struct instantiation (not `pub struct CognitiveSuiteInput { ... }`)
            let is_struct_def = idx > 0
                && tokens
                    .get(idx.saturating_sub(1))
                    .is_some_and(|prev| is_ident(prev, "struct"));

            if !is_struct_def {
                let fields_slice = tokens
                    .get(idx.saturating_add(2)..close_brace)
                    .unwrap_or_default();
                if has_literal_zero_cognitive_placeholders(fields_slice) {
                    findings.push(Finding {
                        file: rel_path.to_string(),
                        line: tok.line,
                        rule: WiringRule::Wire003FakeNoOpWiring,
                        detail: "placeholder CognitiveSuiteInput with hardcoded 'expected_min_tests: 0', 'executed_tests: 0', and 'stdout: Vec::new()' in production src/".to_string(),
                    });
                }
            }
        }
        idx = idx.saturating_add(1);
    }
}

fn has_literal_zero_cognitive_placeholders(fields_slice: &[&Token]) -> bool {
    let mut expected_min_zero = false;
    let mut executed_zero = false;
    let mut stdout_empty_vec = false;

    for entry in split_top_level_commas(fields_slice) {
        let Some(first) = entry.first().copied() else {
            continue;
        };
        let TokenKind::Ident(field_name) = &first.kind else {
            continue;
        };
        if !entry.get(1).is_some_and(|t| is_punct(t, ":")) {
            continue;
        }
        let val_tokens = entry.get(2..).unwrap_or_default();

        match field_name.as_str() {
            "expected_min_tests" if is_zero_integer_literal(val_tokens) => {
                expected_min_zero = true;
            }
            "executed_tests" if is_zero_integer_literal(val_tokens) => {
                executed_zero = true;
            }
            "stdout" if is_empty_vec_placeholder(val_tokens) => {
                stdout_empty_vec = true;
            }
            _ => {}
        }
    }

    expected_min_zero && executed_zero && stdout_empty_vec
}

fn is_zero_integer_literal(tokens: &[&Token]) -> bool {
    if tokens.len() != 1 {
        return false;
    }
    let Some(tok) = tokens.first() else {
        return false;
    };
    let TokenKind::Number(raw) = &tok.kind else {
        return false;
    };
    // Strip integer suffixes (`usize`, `u32`, `u64`, `i32`, etc.) and `_` separators
    let digits_only: String = raw
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '_')
        .filter(|c| *c != '_')
        .collect();
    !digits_only.is_empty() && digits_only.chars().all(|c| c == '0')
}

fn is_empty_vec_placeholder(tokens: &[&Token]) -> bool {
    // Matches `Vec::new()`, `std::vec::Vec::new()`, `alloc::vec::Vec::new()`, `Vec::default()`,
    // `Default::default()`, or `vec![]` / `vec!()`
    let len = tokens.len();
    if len == 4
        && tokens.first().is_some_and(|t| is_ident(t, "vec"))
        && tokens.get(1).is_some_and(|t| is_punct(t, "!"))
        && ((tokens.get(2).is_some_and(|t| is_punct(t, "["))
            && tokens.get(3).is_some_and(|t| is_punct(t, "]")))
            || (tokens.get(2).is_some_and(|t| is_punct(t, "("))
                && tokens.get(3).is_some_and(|t| is_punct(t, ")"))))
    {
        return true;
    }

    if len >= 5
        && tokens
            .get(len.saturating_sub(2))
            .is_some_and(|t| is_punct(t, "("))
        && tokens
            .get(len.saturating_sub(1))
            .is_some_and(|t| is_punct(t, ")"))
        && tokens
            .get(len.saturating_sub(3))
            .is_some_and(|t| is_ident(t, "new") || is_ident(t, "default"))
        && tokens
            .get(len.saturating_sub(4))
            .is_some_and(|t| is_punct(t, "::"))
        && tokens
            .get(len.saturating_sub(5))
            .is_some_and(|t| is_ident(t, "Vec") || is_ident(t, "Default"))
    {
        return true;
    }

    false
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
    attr_tokens.first().is_some_and(|t| is_ident(t, "cfg"))
        && attr_tokens.iter().any(|t| is_ident(t, "test"))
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
            if let Some(slice) = tokens.get(start..idx)
                && !slice.is_empty()
            {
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
