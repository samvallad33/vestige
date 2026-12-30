//! Whole-crate pure-Rust fail-open & error-swallowing AST gate (`AST-FAIL-OPEN-001`).
//!
//! Scans every non-test `.rs` file inside the Vestige Security Zone on every PR.
//! Inline `// SILENT-OK:` comments are NEVER honored. The sole escape hatch is an
//! explicit relative path entry in CODEOWNERS-locked `.github/fail-open-allowlist.toml`.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use crate::lexer::{Token, TokenKind, lex_rust};
use crate::silent_failures::test_module_start;

pub const ALLOWLIST_REL_PATH: &str = ".github/fail-open-allowlist.toml";

const CLEANUP_ALLOWLIST: &[&str] = &[
    "remove_file",
    "remove_dir_all",
    "writeln",
    "write",
    "write_fmt",
    "eprintln",
    "flush",
    "kill",
    "wait",
    "set_nodelay",
    "set_read_timeout",
    "set_write_timeout",
    "set_nonblocking",
    "unlock",
    "drop",
    "pop_front",
    "pop",
    "next",
    "black_box",
    "send",
    "send_to",
    "observe",
    "install_seed_guard_provider",
];

const EXEMPT_TRY_METHODS: &[&str] = &["try_from", "try_into", "try_from_slice", "try_with"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FailOpenRule {
    RuleALetUnderscore,
    RuleBOkOnSecurityCall,
    RuleCErrSwallow,
    RuleDUnwrapOrOnFallible,
}

impl FailOpenRule {
    pub const fn label(self) -> &'static str {
        match self {
            Self::RuleALetUnderscore => "Rule A",
            Self::RuleBOkOnSecurityCall => "Rule B",
            Self::RuleCErrSwallow => "Rule C",
            Self::RuleDUnwrapOrOnFallible => "Rule D",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FailOpenFinding {
    pub file: String,
    pub line: usize,
    pub rule: FailOpenRule,
    pub detail: String,
}

impl fmt::Display for FailOpenFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}: AST-FAIL-OPEN-001 [{}]: {}",
            self.file,
            self.line,
            self.rule.label(),
            self.detail
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FailOpenReport {
    pub scanned_files: usize,
    pub allowlisted_files: usize,
    pub findings: Vec<FailOpenFinding>,
}

impl FailOpenReport {
    pub fn is_clean(&self) -> bool {
        self.findings.is_empty()
    }
}

pub fn is_security_zone_file(rel: &str) -> bool {
    if !Path::new(rel)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
    {
        return false;
    }
    let name = Path::new(rel)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if matches!(name, "tests.rs")
        || name.ends_with("_test.rs")
        || name.ends_with("_tests.rs")
        || rel.contains("/tests/")
    {
        return false;
    }
    rel.starts_with("crates/vestige-hook/src/")
        || rel == "crates/vestige-mcp/src/native_gate.rs"
        || rel.starts_with("crates/vestige-mcp/src/native_gate/")
        || rel == "crates/vestige-mcp/src/tools/reflex.rs"
        || rel.starts_with("crates/vestige-mcp/src/tools/reflex/")
        || rel == "crates/vestige-mcp/src/seed_provider.rs"
        || rel.starts_with("crates/vestige-mcp/src/seed_provider/")
        || rel == "crates/vestige-mcp/src/store_registry.rs"
        || rel == "crates/vestige-mcp/src/strata_memory.rs"
        || rel.starts_with("crates/strata/src/")
}

/// Parses `paths = [ "rel/path.rs", ... ]` from `.github/fail-open-allowlist.toml`.
pub fn parse_allowlist(toml_text: &str) -> BTreeSet<String> {
    let mut set = BTreeSet::new();
    let mut in_paths = false;
    for raw in toml_text.lines() {
        let no_comment = raw.split('#').next().unwrap_or("").trim();
        if no_comment.is_empty() {
            continue;
        }
        if !in_paths {
            if let Some(rest) = no_comment.strip_prefix("paths") {
                let rest = rest.trim_start();
                if let Some(after_eq) = rest.strip_prefix('=') {
                    let after_eq = after_eq.trim_start();
                    if let Some(after_open) = after_eq.strip_prefix('[') {
                        in_paths = true;
                        collect_quoted_strings(after_open, &mut set);
                        if after_open.contains(']') {
                            in_paths = false;
                        }
                    }
                }
            }
            continue;
        }
        collect_quoted_strings(no_comment, &mut set);
        if no_comment.contains(']') {
            in_paths = false;
        }
    }
    set
}

fn collect_quoted_strings(segment: &str, out: &mut BTreeSet<String>) {
    let mut rest = segment;
    while let Some(open) = rest.find('"') {
        let after_open = rest.get(open + 1..).unwrap_or("");
        let Some(close) = after_open.find('"') else {
            break;
        };
        let entry = after_open.get(..close).unwrap_or("").trim();
        if !entry.is_empty() {
            out.insert(entry.replace('\\', "/"));
        }
        rest = after_open.get(close + 1..).unwrap_or("");
    }
}

pub fn audit_fail_open(workspace_root: &Path) -> Result<FailOpenReport, String> {
    let allowlist_path = workspace_root.join(ALLOWLIST_REL_PATH);
    let allowlist = if allowlist_path.is_file() {
        let raw = fs::read_to_string(&allowlist_path)
            .map_err(|e| format!("failed reading {}: {e}", allowlist_path.display()))?;
        parse_allowlist(&raw)
    } else {
        BTreeSet::new()
    };

    let mut files = Vec::new();
    for subdir in [
        "crates/vestige-hook/src",
        "crates/vestige-mcp/src",
        "crates/strata/src",
    ] {
        let dir = workspace_root.join(subdir);
        if dir.is_dir() {
            collect_rs_files(&dir, &mut files)?;
        }
    }
    files.sort();

    let mut scanned_files = 0usize;
    let mut allowlisted_files = 0usize;
    let mut findings = Vec::new();

    for path in files {
        let rel = normalize_rel(workspace_root, &path);
        if !is_security_zone_file(&rel) {
            continue;
        }
        if allowlist.contains(&rel) {
            allowlisted_files = allowlisted_files.saturating_add(1);
            continue;
        }
        let src = fs::read_to_string(&path)
            .map_err(|e| format!("failed reading {}: {e}", path.display()))?;
        scanned_files = scanned_files.saturating_add(1);
        scan_rust_source(&rel, &src, &mut findings);
    }

    findings.sort();
    findings.dedup();
    Ok(FailOpenReport {
        scanned_files,
        allowlisted_files,
        findings,
    })
}

/// Scans a single non-test Rust source string without honoring any `// SILENT-OK:` comments.
pub fn scan_rust_source(rel: &str, src: &str, findings: &mut Vec<FailOpenFinding>) {
    let test_start = test_module_start(src);
    let raw_tokens = lex_rust(src);
    let tokens: Vec<Token> = raw_tokens
        .into_iter()
        .filter(|t| {
            !matches!(
                t.kind,
                TokenKind::LineComment(_) | TokenKind::BlockComment(_)
            ) && test_start.is_none_or(|start| t.line < start)
        })
        .collect();

    let mut i = 0usize;
    while i < tokens.len() {
        // Rule A: `let _ = <expr>;`
        if is_ident(&tokens, i, "let")
            && is_ident(&tokens, i + 1, "_")
            && is_punct(&tokens, i + 2, "=")
        {
            let line = tokens.get(i).map_or(0, |t| t.line);
            if let Some(semi_idx) = find_stmt_end(&tokens, i + 3) {
                let expr = tokens.get(i + 3..semi_idx).unwrap_or(&[]);
                if !expr.is_empty() && !is_question_propagated(expr) && !is_inert_discard(expr) {
                    let target = extract_discard_callee(expr);
                    if !target
                        .as_deref()
                        .is_some_and(|t| CLEANUP_ALLOWLIST.contains(&t))
                    {
                        let shown = target.unwrap_or_else(|| "<expr>".to_string());
                        findings.push(FailOpenFinding {
                            file: rel.to_string(),
                            line,
                            rule: FailOpenRule::RuleALetUnderscore,
                            detail: format!(
                                "`let _ = ...` discards result of `{shown}` outside cleanup allowlist"
                            ),
                        });
                    }
                }
            }
        }

        // Rule B: `.ok()` on security/IO/parse calls
        if is_punct(&tokens, i, ".")
            && is_ident(&tokens, i + 1, "ok")
            && is_punct(&tokens, i + 2, "(")
            && is_punct(&tokens, i + 3, ")")
            && let Some(callee) = extract_preceding_callee(&tokens, i)
            && is_rule_b_callee(&callee)
        {
            let line = tokens.get(i + 1).map_or(0, |t| t.line);
            findings.push(FailOpenFinding {
                file: rel.to_string(),
                line,
                rule: FailOpenRule::RuleBOkOnSecurityCall,
                detail: format!("`.ok()` swallows error from `{callee}`"),
            });
        }

        // Rule C: `Err(_) => None | Ok(_) | true | false | Vec::new()`
        if is_ident(&tokens, i, "Err")
            && is_punct(&tokens, i + 1, "(")
            && (is_ident(&tokens, i + 2, "_") || is_punct(&tokens, i + 2, "."))
            && is_punct(&tokens, i + 3, ")")
            && is_punct(&tokens, i + 4, "=>")
            && let Some(swallow) = match_swallow_body(&tokens, i + 5)
        {
            let line = tokens.get(i).map_or(0, |t| t.line);
            findings.push(FailOpenFinding {
                file: rel.to_string(),
                line,
                rule: FailOpenRule::RuleCErrSwallow,
                detail: format!("`Err(_) => {swallow}` silently swallows error"),
            });
        }

        // Rule D: `.unwrap_or_default()` / `.unwrap_or(true|false)` on fallible parsers/loaders
        if is_punct(&tokens, i, ".") {
            let is_uod = is_ident(&tokens, i + 1, "unwrap_or_default")
                && is_punct(&tokens, i + 2, "(")
                && is_punct(&tokens, i + 3, ")");
            let is_uo_bool = is_ident(&tokens, i + 1, "unwrap_or")
                && is_punct(&tokens, i + 2, "(")
                && (is_ident(&tokens, i + 3, "false") || is_ident(&tokens, i + 3, "true"))
                && is_punct(&tokens, i + 4, ")");
            if (is_uod || is_uo_bool)
                && let Some(callee) = extract_preceding_callee(&tokens, i)
                && is_rule_d_callee(&callee)
            {
                let line = tokens.get(i + 1).map_or(0, |t| t.line);
                let meth = if is_uod {
                    "unwrap_or_default()"
                } else {
                    "unwrap_or(bool)"
                };
                findings.push(FailOpenFinding {
                    file: rel.to_string(),
                    line,
                    rule: FailOpenRule::RuleDUnwrapOrOnFallible,
                    detail: format!("`.{meth}` swallows failure from `{callee}`"),
                });
            }
        }

        i += 1;
    }
}

fn is_ident(tokens: &[Token], idx: usize, name: &str) -> bool {
    matches!(tokens.get(idx).map(|t| &t.kind), Some(TokenKind::Ident(id)) if id == name)
}

fn is_punct(tokens: &[Token], idx: usize, sym: &str) -> bool {
    matches!(tokens.get(idx).map(|t| &t.kind), Some(TokenKind::Punct(p)) if p == sym)
}

fn find_stmt_end(tokens: &[Token], start: usize) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = start;
    while let Some(tok) = tokens.get(i) {
        if let TokenKind::Punct(p) = &tok.kind {
            match p.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth = depth.saturating_sub(1),
                ";" if depth == 0 => return Some(i),
                _ => {}
            }
        }
        i += 1;
    }
    None
}

fn is_question_propagated(expr: &[Token]) -> bool {
    expr.last()
        .is_some_and(|t| matches!(&t.kind, TokenKind::Punct(p) if p == "?"))
}

fn is_inert_discard(expr: &[Token]) -> bool {
    // Allow `let _ = var;` or `let _ = self.field;` with no call/macro invocation.
    !expr
        .iter()
        .any(|t| matches!(&t.kind, TokenKind::Punct(p) if p == "(" || p == "!"))
}

fn extract_discard_callee(expr: &[Token]) -> Option<String> {
    // Return macro name immediately on top-level `ident!`; for method chains like
    // `std::io::stderr().flush()`, prefer the outermost (final) call target identifier.
    let mut last_ident: Option<String> = None;
    let mut last_call: Option<String> = None;
    let mut depth = 0usize;
    for tok in expr {
        match &tok.kind {
            TokenKind::Ident(id) if depth == 0 => {
                if id != "await" {
                    last_ident = Some(id.clone());
                }
            }
            TokenKind::Punct(p) if p == "(" => {
                if depth == 0 && last_ident.is_some() {
                    last_call = last_ident.take();
                }
                depth += 1;
            }
            TokenKind::Punct(p) if p == "!" && depth == 0 && last_ident.is_some() => {
                return last_ident;
            }
            TokenKind::Punct(p) if p == "[" || p == "{" => depth += 1,
            TokenKind::Punct(p) if p == ")" || p == "]" || p == "}" => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }
    }
    last_call.or(last_ident)
}

fn extract_preceding_callee(tokens: &[Token], dot_idx: usize) -> Option<String> {
    if dot_idx == 0 {
        return None;
    }
    let mut end = dot_idx - 1;
    // Skip `.await` or turbofish/generics only if paren precedes directly.
    if !is_punct(tokens, end, ")") {
        return None;
    }
    let mut depth = 0usize;
    let mut open_idx = None;
    let mut j = end;
    loop {
        if is_punct(tokens, j, ")") {
            depth += 1;
        } else if is_punct(tokens, j, "(") {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                open_idx = Some(j);
                break;
            }
        }
        if j == 0 {
            break;
        }
        j -= 1;
    }
    let open = open_idx?;
    if open == 0 {
        return None;
    }
    end = open - 1;
    // Skip turbofish `::<...>` before `(`.
    if is_punct(tokens, end, ">") {
        let mut g_depth = 0usize;
        loop {
            if is_punct(tokens, end, ">") {
                g_depth += 1;
            } else if is_punct(tokens, end, "<") {
                g_depth = g_depth.saturating_sub(1);
                if g_depth == 0 {
                    if end > 0 && is_punct(tokens, end - 1, "::") {
                        end = end.saturating_sub(2);
                    } else {
                        end = end.saturating_sub(1);
                    }
                    break;
                }
            }
            if end == 0 {
                return None;
            }
            end -= 1;
        }
    }
    let TokenKind::Ident(method) = &tokens.get(end)?.kind else {
        return None;
    };
    if end >= 2
        && is_punct(tokens, end - 1, "::")
        && let Some(TokenKind::Ident(qualifier)) = tokens.get(end - 2).map(|t| &t.kind)
    {
        return Some(format!("{qualifier}::{method}"));
    }
    Some(method.clone())
}

fn is_rule_b_callee(callee: &str) -> bool {
    let bare = callee.rsplit("::").next().unwrap_or(callee);
    if EXEMPT_TRY_METHODS.contains(&bare) {
        return false;
    }
    matches!(callee, "fs::write" | "fs::rename")
        || callee.starts_with("serde_json::from_")
        || callee.starts_with("serde_json::to_")
        || bare == "retire_live"
        || bare.starts_with("try_")
        || bare.starts_with("verify")
        || bare.starts_with("validate")
        || bare.starts_with("load")
        || bare.starts_with("append_receipt")
}

fn is_rule_d_callee(callee: &str) -> bool {
    let bare = callee.rsplit("::").next().unwrap_or(callee);
    if EXEMPT_TRY_METHODS.contains(&bare) {
        return false;
    }
    callee.starts_with("serde_json::from_")
        || matches!(callee, "serde_json::to_vec" | "serde_json::to_string")
        || bare.starts_with("try_")
}

fn match_swallow_body(tokens: &[Token], start: usize) -> Option<&'static str> {
    if is_ident(tokens, start, "None") {
        return Some("None");
    }
    if is_ident(tokens, start, "true") {
        return Some("true");
    }
    if is_ident(tokens, start, "false") {
        return Some("false");
    }
    if is_ident(tokens, start, "Ok") && is_punct(tokens, start + 1, "(") {
        return Some("Ok(_)");
    }
    if is_ident(tokens, start, "Vec")
        && is_punct(tokens, start + 1, "::")
        && is_ident(tokens, start + 2, "new")
        && is_punct(tokens, start + 3, "(")
        && is_punct(tokens, start + 4, ")")
    {
        return Some("Vec::new()");
    }
    None
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|e| format!("failed reading dir {}: {e}", dir.display()))?;
    for entry_res in entries {
        let entry =
            entry_res.map_err(|e| format!("failed reading entry in {}: {e}", dir.display()))?;
        let path = entry.path();
        if path.is_dir() {
            collect_rs_files(&path, out)?;
        } else if path.is_file()
            && path
                .extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("rs"))
        {
            out.push(path);
        }
    }
    Ok(())
}

fn normalize_rel(root: &Path, full: &Path) -> String {
    let rel = full.strip_prefix(root).unwrap_or(full);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}
