//! Rule AST-004: Anti-sloppy-test, anti-tautology, anti-mock-daemon, and
//! anti-`--control-plane` referee auditor over tokenized Rust AST streams.

use crate::lexer::{Token, TokenKind};
use crate::{AstRule, Finding};

#[path = "tests_audit/tautology.rs"]
mod tautology;
#[path = "tests_audit/tokens.rs"]
mod tokens;
use tautology::{body_has_meaningful_verification, scan_tautological_assertions};
use tokens::{
    body_contains_ident, delimiter_pair, find_matching_delimiter, is_assert_macro_name,
    is_cfg_test_attr, is_discarded_at, is_fn_qualifier, is_ident, is_punct, is_should_panic_attr,
    is_test_attr, parse_outer_attribute, render_tokens, split_top_level_commas, split_top_level_eq,
    strip_outer_parens,
};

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
