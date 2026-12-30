use std::collections::{BTreeMap, BTreeSet};

use ra_ap_syntax::ast::{self, AstNode, HasAttrs, HasName, LiteralKind};
use ra_ap_syntax::{Edition, SourceFile, SyntaxKind, WalkEvent};

use crate::deny::{has_rust_blindspot_attr, is_load_bearing_code, is_symbol_session_created};
use crate::tier0::line_in_ranges;

fn line_span_is_isolated(source: &str, start_off: usize, end_off: usize) -> bool {
    let line_start = source
        .get(..start_off)
        .and_then(|s| s.rfind('\n').map(|p| p + 1))
        .unwrap_or(0);
    let before = source.get(line_start..start_off).unwrap_or("");
    if !before.trim().is_empty() {
        return false;
    }
    let line_end = source
        .get(end_off..)
        .and_then(|s| s.find('\n').map(|p| end_off + p))
        .unwrap_or(source.len());
    let after = source.get(end_off..line_end).unwrap_or("").trim();
    after.is_empty() || after == ";"
}

pub(super) fn find_rust_dup_test_lines(
    source: &str,
    touched: &[(usize, usize)],
    created_symbols: &BTreeSet<String>,
) -> BTreeSet<usize> {
    let mut drop_lines = BTreeSet::new();
    let parsed = SourceFile::parse(source, Edition::Edition2024);
    let root = parsed.syntax_node();
    let mut seen_bodies: BTreeMap<String, String> = BTreeMap::new();
    for event in root.preorder() {
        if let WalkEvent::Enter(node) = event
            && let Some(fn_node) = ast::Fn::cast(node.clone())
        {
            let has_test_attr = fn_node
                .attrs()
                .any(|attr| attr.syntax().text().to_string().replace(' ', "") == "#[test]");
            if !has_test_attr {
                continue;
            }
            let text = node.text().to_string();
            if has_rust_blindspot_attr(&text, false) || is_load_bearing_code(&text) {
                continue;
            }
            let start_off = usize::from(node.text_range().start());
            let end_off = usize::from(node.text_range().end());
            if !line_span_is_isolated(source, start_off, end_off) {
                continue;
            }
            let start_line = source
                .get(..start_off)
                .map_or(1, |s| s.bytes().filter(|b| *b == b'\n').count() + 1);
            let end_line = source.get(..end_off).map_or(start_line, |s| {
                s.bytes().filter(|b| *b == b'\n').count() + 1
            });
            let fn_name = fn_node.name().map_or_default(|n| n.text().to_string());
            if is_symbol_session_created(&fn_name, created_symbols) {
                continue;
            }
            let Some(body) = fn_node.body() else {
                continue;
            };
            let norm_body: String = body
                .syntax()
                .text()
                .to_string()
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            let scope_key = node
                .parent()
                .map_or_default(|p| usize::from(p.text_range().start()).to_string());
            let sig = format!("{scope_key}::{norm_body}");
            if let std::collections::btree_map::Entry::Vacant(e) = seen_bodies.entry(sig) {
                e.insert(fn_name);
            } else if (start_line..=end_line).all(|ln| line_in_ranges(ln, touched)) {
                for ln in start_line..=end_line {
                    drop_lines.insert(ln);
                }
            }
        }
    }
    drop_lines
}

pub(super) fn find_dead_if_false_lines(
    source: &str,
    touched: &[(usize, usize)],
) -> BTreeSet<usize> {
    let mut drop_lines = BTreeSet::new();
    let parsed = SourceFile::parse(source, Edition::Edition2024);
    let root = parsed.syntax_node();
    for event in root.preorder() {
        if let WalkEvent::Enter(node) = event
            && let Some(if_expr) = ast::IfExpr::cast(node.clone())
        {
            if node
                .parent()
                .is_none_or(|p| p.kind() != SyntaxKind::EXPR_STMT)
            {
                continue;
            }
            if if_expr.else_branch().is_some() {
                continue;
            }
            let Some(cond) = if_expr.condition() else {
                continue;
            };
            let Some(lit) = ast::Literal::cast(cond.syntax().clone()) else {
                continue;
            };
            if !matches!(lit.kind(), LiteralKind::Bool(false)) {
                continue;
            }
            let text = node.text().to_string();
            if has_rust_blindspot_attr(&text, false) || is_load_bearing_code(&text) {
                continue;
            }
            let start_off = usize::from(node.text_range().start());
            let end_off = usize::from(node.text_range().end());
            if !line_span_is_isolated(source, start_off, end_off) {
                continue;
            }
            let start_line = source
                .get(..start_off)
                .map_or(1, |s| s.bytes().filter(|b| *b == b'\n').count() + 1);
            let end_line = source.get(..end_off).map_or(start_line, |s| {
                s.bytes().filter(|b| *b == b'\n').count() + 1
            });
            if (start_line..=end_line).all(|ln| line_in_ranges(ln, touched)) {
                for ln in start_line..=end_line {
                    drop_lines.insert(ln);
                }
            }
        }
    }
    drop_lines
}

pub(super) fn multiline_string_lines(
    source: &str,
    is_rust: bool,
    is_py: bool,
    is_ts: bool,
) -> BTreeSet<usize> {
    let mut inside = BTreeSet::new();
    if is_rust {
        let parsed = SourceFile::parse(source, Edition::Edition2024);
        for tok in parsed.syntax_node().descendants_with_tokens() {
            if let Some(t) = tok.as_token()
                && matches!(
                    t.kind(),
                    SyntaxKind::STRING | SyntaxKind::BYTE_STRING | SyntaxKind::C_STRING
                )
            {
                let start_off = usize::from(t.text_range().start());
                let end_off = usize::from(t.text_range().end());
                let s_ln = source
                    .get(..start_off)
                    .map_or(1, |s| s.bytes().filter(|b| *b == b'\n').count() + 1);
                let e_ln = source
                    .get(..end_off)
                    .map_or(s_ln, |s| s.bytes().filter(|b| *b == b'\n').count() + 1);
                if e_ln > s_ln {
                    for ln in s_ln..=e_ln {
                        inside.insert(ln);
                    }
                }
            }
        }
    } else if is_py || is_ts {
        let mut in_triple: Option<&str> = None;
        let mut in_backtick = false;
        for (idx, line) in source.lines().enumerate() {
            let ln = idx + 1;
            if let Some(delim) = in_triple {
                inside.insert(ln);
                if line.contains(delim) {
                    in_triple = None;
                }
                continue;
            }
            if is_py && (line.contains("\"\"\"") || line.contains("'''")) {
                let d = if line.contains("\"\"\"") {
                    "\"\"\""
                } else {
                    "'''"
                };
                if line.matches(d).count() % 2 == 1 {
                    in_triple = Some(d);
                    inside.insert(ln);
                }
            } else if is_ts && (in_backtick || line.contains('`')) {
                if in_backtick {
                    inside.insert(ln);
                }
                if line.matches('`').count() % 2 == 1 {
                    in_backtick = !in_backtick;
                    inside.insert(ln);
                }
            }
        }
    }
    inside
}
