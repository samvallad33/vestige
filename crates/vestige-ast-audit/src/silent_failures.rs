//! CI Gate: Deny new unannotated silent-failure patterns on critical paths.
//!
//! Pure-Rust replacement for `scripts/check-silent-failures.py`.
//! Scans added lines in security, hook, receipt, passport, rule, and Strata
//! storage modules for bare `.ok()`, empty `catch {}`, `unwrap_or_default()`,
//! and discarded `let _ =` unless annotated with `// SILENT-OK: <reason>`.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::lexer::{TokenKind, lex_rust};

const CRITICAL_PREFIXES: &[&str] = &[
    "crates/vestige-hook/src/",
    "crates/vestige-mcp/src/native_gate.rs",
    "crates/vestige-mcp/src/native_gate/",
    "crates/vestige-mcp/src/native_hook.rs",
    "crates/vestige-mcp/src/native_init_proxy.rs",
    "crates/vestige-mcp/src/native_init_proxy/",
    "crates/vestige-mcp/src/tools/reflex",
    "crates/vestige-mcp/src/cognitive_kernel.rs",
    "crates/vestige-mcp/src/cognitive_kernel/",
    "crates/vestige-mcp/src/server/",
    "crates/vestige-mcp/src/attach/",
    "crates/strata/src/",
    "packages/vestige-mcp-npm/",
    "packages/vestige-client",
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SilentFinding {
    pub file: String,
    pub line: usize,
    pub label: &'static str,
    pub snippet: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SilentFailureReport {
    pub findings: Vec<SilentFinding>,
}

/// Returns the 1-indexed line where the inline `#[cfg(test)] mod <name> {` module begins.
/// A `#[cfg(test)]` on a `use`, helper function, or `mod name;` declaration does not end
/// production code in a file.
pub fn test_module_start(src: &str) -> Option<usize> {
    let tokens = lex_rust(src);
    let mut i = 0usize;
    while i < tokens.len() {
        if is_cfg_test_attr(&tokens, i) {
            let start_line = tokens.get(i).map_or(0, |t| t.line);
            let mut j = skip_attr_block(&tokens, i);
            while j < tokens.len() {
                match tokens.get(j).map(|t| &t.kind) {
                    Some(TokenKind::LineComment(_) | TokenKind::BlockComment(_)) => j += 1,
                    Some(TokenKind::Punct(p)) if p == "#" => {
                        j = skip_attr_block(&tokens, j);
                    }
                    _ => break,
                }
            }
            if is_inline_mod_header(&tokens, j) {
                return Some(start_line);
            }
        }
        i += 1;
    }
    None
}

fn is_cfg_test_attr(tokens: &[crate::lexer::Token], i: usize) -> bool {
    let Some(t0) = tokens.get(i) else {
        return false;
    };
    if !matches!(&t0.kind, TokenKind::Punct(p) if p == "#") {
        return false;
    }
    matches!(
        (
            tokens.get(i + 1).map(|t| &t.kind),
            tokens.get(i + 2).map(|t| &t.kind),
            tokens.get(i + 3).map(|t| &t.kind),
            tokens.get(i + 4).map(|t| &t.kind),
            tokens.get(i + 5).map(|t| &t.kind),
            tokens.get(i + 6).map(|t| &t.kind),
        ),
        (
            Some(TokenKind::Punct(b0)),
            Some(TokenKind::Ident(cfg)),
            Some(TokenKind::Punct(p0)),
            Some(TokenKind::Ident(test)),
            Some(TokenKind::Punct(p1)),
            Some(TokenKind::Punct(b1)),
        ) if b0 == "[" && cfg == "cfg" && p0 == "(" && test == "test" && p1 == ")" && b1 == "]"
    )
}

fn skip_attr_block(tokens: &[crate::lexer::Token], i: usize) -> usize {
    let mut j = i + 1;
    if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Punct(p)) if p == "!") {
        j += 1;
    }
    if !matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Punct(p)) if p == "[") {
        return i + 1;
    }
    let mut depth = 0usize;
    while let Some(tok) = tokens.get(j) {
        if let TokenKind::Punct(p) = &tok.kind {
            if p == "[" {
                depth += 1;
            } else if p == "]" {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return j + 1;
                }
            }
        }
        j += 1;
    }
    j
}

fn is_inline_mod_header(tokens: &[crate::lexer::Token], mut j: usize) -> bool {
    if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Ident(id)) if id == "pub") {
        j += 1;
        if matches!(tokens.get(j).map(|t| &t.kind), Some(TokenKind::Punct(p)) if p == "(") {
            let mut depth = 0usize;
            while let Some(tok) = tokens.get(j) {
                if let TokenKind::Punct(p) = &tok.kind {
                    if p == "(" {
                        depth += 1;
                    } else if p == ")" {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            j += 1;
                            break;
                        }
                    }
                }
                j += 1;
            }
        }
    }
    matches!(
        (
            tokens.get(j).map(|t| &t.kind),
            tokens.get(j + 1).map(|t| &t.kind),
            tokens.get(j + 2).map(|t| &t.kind),
        ),
        (
            Some(TokenKind::Ident(m)),
            Some(TokenKind::Ident(_)),
            Some(TokenKind::Punct(brace)),
        ) if m == "mod" && brace == "{"
    )
}

/// Scans a single added line for unannotated silent-failure patterns.
pub fn scan_added_line(line: &str) -> Vec<&'static str> {
    if line.contains("SILENT-OK:") {
        return Vec::new();
    }
    let stripped = line.trim();
    if stripped.starts_with("//") || stripped.starts_with("/*") {
        return Vec::new();
    }
    let mut hits = Vec::new();
    if line.contains(".ok()") {
        hits.push("bare-.ok()");
    }
    if line.contains(".unwrap_or_default()") {
        hits.push("unwrap_or_default()");
    }
    if has_discarded_let_underscore(line) {
        hits.push("discarded-let-underscore");
        if line.contains(".sync_all()") {
            hits.push("discarded-sync_all()");
        }
    }
    if has_empty_catch(line) {
        hits.push("empty-catch");
    }
    if line.contains(".is_ok_and(") {
        hits.push("is_ok_and()");
    }
    if line.contains("PoisonError::into_inner") {
        hits.push("PoisonError::into_inner");
    }
    if has_serde_json_unwrap_or(line) {
        hits.push("serde_json-unwrap_or");
    }
    hits
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn has_discarded_let_underscore(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let matched_let = bytes.get(i..i + 3) == Some(b"let")
            && (i == 0 || !bytes.get(i - 1).copied().is_some_and(is_ident_byte))
            && bytes.get(i + 3).is_some_and(u8::is_ascii_whitespace);
        if matched_let {
            let mut j = i + 3;
            while bytes.get(j).is_some_and(u8::is_ascii_whitespace) {
                j += 1;
            }
            if bytes.get(j) == Some(&b'_') {
                let mut k = j + 1;
                while bytes.get(k).is_some_and(u8::is_ascii_whitespace) {
                    k += 1;
                }
                if bytes.get(k) == Some(&b'=') && bytes.get(k + 1) != Some(&b'=') {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn has_empty_catch(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut i = 0usize;
    while i + 5 <= bytes.len() {
        let matched_catch = bytes.get(i..i + 5) == Some(b"catch")
            && (i == 0 || !bytes.get(i - 1).copied().is_some_and(is_ident_byte))
            && !bytes.get(i + 5).copied().is_some_and(is_ident_byte);
        if matched_catch {
            let mut j = i + 5;
            while bytes.get(j).is_some_and(u8::is_ascii_whitespace) {
                j += 1;
            }
            if bytes.get(j) == Some(&b'(') {
                j += 1;
                while let Some(&b) = bytes.get(j) {
                    j += 1;
                    if b == b')' {
                        break;
                    }
                }
                while bytes.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
            }
            if bytes.get(j) == Some(&b'{') {
                j += 1;
                while bytes.get(j).is_some_and(u8::is_ascii_whitespace) {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'}') {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn has_serde_json_unwrap_or(line: &str) -> bool {
    let mut rest = line;
    while let Some(idx) = rest.find("serde_json::to_") {
        let after = rest.get(idx + "serde_json::to_".len()..).unwrap_or("");
        let fn_end = after
            .find(|c: char| !(c.is_ascii_lowercase() || c == '_'))
            .unwrap_or(after.len());
        let after_fn = after.get(fn_end..).unwrap_or("");
        if let Some(in_paren) = after_fn.strip_prefix('(')
            && let Some(close) = in_paren.find(')')
            && in_paren
                .get(close + 1..)
                .is_some_and(|tail| tail.starts_with(".unwrap_or"))
        {
            return true;
        }
        rest = after;
    }
    false
}

fn parse_hunk_new_start(raw: &str) -> Option<usize> {
    let after_at = raw.strip_prefix("@@ ")?;
    let plus_idx = after_at.find(" +")?;
    let after_plus = after_at.get(plus_idx + 2..)?;
    let num_end = after_plus
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(after_plus.len());
    after_plus.get(..num_end)?.parse::<usize>().ok()
}

/// Runs `git diff -U0 <base_ref> -- <CRITICAL_PREFIXES>` and checks added lines.
pub fn check_silent_failures(
    workspace_root: &Path,
    base_ref: &str,
) -> Result<SilentFailureReport, String> {
    let mut cmd = Command::new("git");
    cmd.current_dir(workspace_root)
        .args(["diff", "-U0", base_ref, "--"])
        .args(CRITICAL_PREFIXES);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to spawn git diff: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("git diff failed: {}", stderr.trim()));
    }

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut current_file = String::new();
    let mut current_line_no = 0usize;
    let mut cfg_test_starts: BTreeMap<String, Option<usize>> = BTreeMap::new();
    let mut findings = Vec::new();

    for raw in stdout.lines() {
        if let Some(rel) = raw.strip_prefix("+++ b/") {
            current_file = rel.trim().to_string();
            if !cfg_test_starts.contains_key(&current_file) {
                let start = fs::read_to_string(workspace_root.join(&current_file))
                    .ok()
                    .and_then(|src| test_module_start(&src));
                cfg_test_starts.insert(current_file.clone(), start);
            }
            continue;
        }
        if let Some(new_start) = parse_hunk_new_start(raw) {
            current_line_no = new_start;
            continue;
        }
        let Some(added) = raw.strip_prefix('+') else {
            continue;
        };
        if raw.starts_with("+++") {
            continue;
        }
        let ln = current_line_no;
        current_line_no = current_line_no.saturating_add(1);
        if cfg_test_starts
            .get(&current_file)
            .copied()
            .flatten()
            .is_some_and(|start| ln >= start)
        {
            continue;
        }
        let stripped: String = added.trim().chars().take(120).collect();
        for label in scan_added_line(added) {
            findings.push(SilentFinding {
                file: current_file.clone(),
                line: ln,
                label,
                snippet: stripped.clone(),
            });
        }
    }

    Ok(SilentFailureReport { findings })
}
