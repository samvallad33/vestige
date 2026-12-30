use std::collections::BTreeSet;

use imara_diff::{Algorithm, Diff, InternedInput, UnifiedDiffConfig};
use serde::{Deserialize, Serialize};

use crate::deny::{
    has_causal_or_safety_token, has_python_blindspot, has_rust_blindspot_attr, has_ts_blindspot,
    is_directive_or_license_comment, is_load_bearing_code, is_manifest_or_build_file,
    scarf_ident_in_string_literal,
};

#[path = "tier0_ast.rs"]
mod tier0_ast;
use tier0_ast::{find_dead_if_false_lines, find_rust_dup_test_lines, multiline_string_lines};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StrippedHunk {
    pub hunk_id: String,
    pub file: String,
    pub line_range: (usize, usize),
    pub category: String,
    pub lines_removed: usize,
    pub snippet: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AdvisoryFinding {
    pub file: String,
    pub line: usize,
    pub code: String,
    pub message: String,
}

#[derive(Clone, Debug, Default)]
pub struct Tier0FileOutput {
    pub after_source: String,
    pub stripped: Vec<StrippedHunk>,
    pub advisories: Vec<AdvisoryFinding>,
    pub lines_before: usize,
    pub lines_after: usize,
    pub formatting_churn_pct: u8,
}

const STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into", "is", "it", "of",
    "on", "or", "the", "this", "that", "to", "with",
];

const CHANGELOG_VERBS: &[&str] = &[
    "updated ",
    "changed ",
    "replaced ",
    "removed ",
    "added ",
    "now use ",
    "now uses ",
    "previously ",
    "refactored ",
    "moved ",
    "fixed ",
    "switched ",
];

const META_PHRASES: &[&str] = &["as requested", "for clarity", "here we ", "in a real app"];

const SUPPRESSION_TOKENS: &[&str] = &[
    concat!("#[", "allow(dead_code"),
    concat!("#[", "allow(unused"),
    concat!("#[", "allow(clippy::all"),
    concat!("#[", "allow(unsafe_code"),
    concat!("#[", "ignore"),
    "// eslint-disable",
    "@ts-ignore",
    "@ts-nocheck",
    "# noqa",
    "# type: ignore",
    "# pragma: no cover",
    ".skip(",
    ".only(",
];

const DEFENSIVE_BLOAT_TOKENS: &[&str] = &[
    "unwrap_or_else(|_| vec![])",
    "except: pass",
    "catch {}",
    "catch (e) {}",
];

pub fn line_in_ranges(line: usize, ranges: &[(usize, usize)]) -> bool {
    ranges.iter().any(|&(s, e)| line >= s && line <= e)
}

pub fn split_ident_tokens(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        let is_boundary = !c.is_ascii_alphanumeric()
            || (c.is_ascii_uppercase()
                && i > 0
                && chars.get(i - 1).is_some_and(char::is_ascii_lowercase));
        if is_boundary && !buf.is_empty() {
            let tok = buf.to_ascii_lowercase();
            if tok.len() >= 2 && !STOPWORDS.contains(&tok.as_str()) {
                out.insert(tok);
            }
            buf.clear();
        }
        if c.is_ascii_alphanumeric() {
            buf.push(c);
        }
    }
    if !buf.is_empty() {
        let tok = buf.to_ascii_lowercase();
        if tok.len() >= 2 && !STOPWORDS.contains(&tok.as_str()) {
            out.insert(tok);
        }
    }
    out
}

fn has_decorative_emoji(comment: &str) -> bool {
    comment.chars().any(|c| {
        let cp = u32::from(c);
        (0x1F300..=0x1FAFF).contains(&cp)
            || matches!(cp, 0x2705 | 0x274C | 0x26A0 | 0x1F680 | 0x2728)
    })
}

fn is_decorative_banner(body: &str) -> bool {
    let sep_count = body
        .chars()
        .filter(|c| matches!(*c, '=' | '-' | '*'))
        .count();
    sep_count >= 20
}

fn is_meta_commentary(comment: &str) -> bool {
    if is_directive_or_license_comment(comment) || has_causal_or_safety_token(comment) {
        return false;
    }
    let body = comment
        .trim()
        .trim_start_matches("//")
        .trim_start_matches('#')
        .trim();
    let lower = body.to_ascii_lowercase();
    if is_decorative_banner(body) || has_decorative_emoji(body) {
        return true;
    }
    if META_PHRASES.iter().any(|p| lower.contains(p)) {
        return true;
    }
    if let Some(verb) = CHANGELOG_VERBS.iter().find(|v| lower.starts_with(*v)) {
        let rest = lower.get(verb.len()..).unwrap_or("");
        if rest.starts_with("to ")
            || rest.starts_with("from ")
            || rest.starts_with("for ")
            || rest.starts_with("with ")
            || verb.starts_with("now use")
            || verb.starts_with("previously")
        {
            return true;
        }
    }
    false
}

fn is_high_overlap_narration(comment: &str, next_stmt: &str) -> bool {
    if is_directive_or_license_comment(comment) || has_causal_or_safety_token(comment) {
        return false;
    }
    let c_body = comment
        .trim()
        .trim_start_matches("//")
        .trim_start_matches('#')
        .trim();
    let c_toks = split_ident_tokens(c_body);
    if c_toks.is_empty() || c_toks.len() > 8 {
        return false;
    }
    let s_toks = split_ident_tokens(next_stmt);
    if s_toks.is_empty() {
        return false;
    }
    let shared = c_toks.iter().filter(|t| s_toks.contains(*t)).count();
    shared * 100 >= c_toks.len() * 85
}

fn is_literal_dead_line(line: &str) -> bool {
    let t = line.trim();
    let lower = t.to_ascii_lowercase();
    if lower.contains("cfg!(")
        || lower.contains("#[cfg(")
        || lower.contains("type_checking")
        || lower.contains("sys.platform")
        || lower.contains("node_env")
        || lower.contains("__debug__")
        || is_load_bearing_code(t)
    {
        return false;
    }
    t == "if false {}"
        || t == "assert!(true);"
        || t == "assert!(true)"
        || t == "expect(true).toBe(true);"
        || t == "expect(true).toBe(true)"
        || t == "assert True"
}

pub fn formatting_churn_percent(before: &str, after: &str) -> u8 {
    let raw_input = InternedInput::new(before, after);
    let mut raw_diff = Diff::compute(Algorithm::Histogram, &raw_input);
    raw_diff.postprocess_lines(&raw_input);
    let raw_patch = raw_diff
        .unified_diff(
            &imara_diff::BasicLineDiffPrinter(&raw_input.interner),
            UnifiedDiffConfig::default(),
            &raw_input,
        )
        .to_string();
    let raw_changed = raw_patch
        .lines()
        .filter(|l| {
            (l.starts_with('+') && !l.starts_with("+++"))
                || (l.starts_with('-') && !l.starts_with("---"))
        })
        .count();
    if raw_changed == 0 {
        return 0;
    }
    let norm = |s: &str| {
        s.lines()
            .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    let nb = norm(before);
    let na = norm(after);
    let ws_input = InternedInput::new(nb.as_str(), na.as_str());
    let mut ws_diff = Diff::compute(Algorithm::Histogram, &ws_input);
    ws_diff.postprocess_lines(&ws_input);
    let ws_patch = ws_diff
        .unified_diff(
            &imara_diff::BasicLineDiffPrinter(&ws_input.interner),
            UnifiedDiffConfig::default(),
            &ws_input,
        )
        .to_string();
    let ws_changed = ws_patch
        .lines()
        .filter(|l| {
            (l.starts_with('+') && !l.starts_with("+++"))
                || (l.starts_with('-') && !l.starts_with("---"))
        })
        .count();
    let fmt_only = raw_changed.saturating_sub(ws_changed);
    let pct = (fmt_only * 100) / raw_changed;
    u8::try_from(pct.min(100)).unwrap_or(100)
}

pub fn run_tier0_on_file(
    rel_path: &str,
    source: &str,
    touched_ranges: &[(usize, usize)],
    created_symbols: &BTreeSet<String>,
    is_lib_crate: bool,
) -> Tier0FileOutput {
    if is_manifest_or_build_file(rel_path) {
        return Tier0FileOutput {
            after_source: source.to_string(),
            lines_before: source.lines().count(),
            lines_after: source.lines().count(),
            ..Tier0FileOutput::default()
        };
    }
    let ext = std::path::Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str());
    let is_rust = ext.is_some_and(|e| e.eq_ignore_ascii_case("rs"));
    let is_ts = ext.is_some_and(|e| {
        e.eq_ignore_ascii_case("ts")
            || e.eq_ignore_ascii_case("tsx")
            || e.eq_ignore_ascii_case("js")
            || e.eq_ignore_ascii_case("jsx")
    });
    let is_py = ext.is_some_and(|e| e.eq_ignore_ascii_case("py"));
    let skip_sym_strip =
        (is_ts && has_ts_blindspot(rel_path, source)) || (is_py && has_python_blindspot(source));

    let dup_lines = if is_rust && !skip_sym_strip {
        find_rust_dup_test_lines(source, touched_ranges, created_symbols)
    } else {
        BTreeSet::new()
    };
    let dead_if_lines = if is_rust {
        find_dead_if_false_lines(source, touched_ranges)
    } else {
        BTreeSet::new()
    };

    let line_sep = if source.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let protected_ml = multiline_string_lines(source, is_rust, is_py, is_ts);
    let lines: Vec<&str> = source.lines().collect();
    let had_trailing_nl = source.ends_with('\n');
    let mut kept = Vec::with_capacity(lines.len());
    let mut stripped = Vec::new();
    let mut advisories = Vec::new();
    let mut hunk_idx = 0usize;

    for (i, &line) in lines.iter().enumerate() {
        let ln = i + 1;
        let in_scope = line_in_ranges(ln, touched_ranges);
        if in_scope {
            let trim = line.trim();
            if SUPPRESSION_TOKENS.iter().any(|t| trim.contains(*t)) {
                advisories.push(AdvisoryFinding {
                    file: rel_path.to_string(),
                    line: ln,
                    code: "SUPPRESSION-SMUGGLE".to_string(),
                    message: format!("Diff-added suppression token: `{trim}`"),
                });
            }
            if DEFENSIVE_BLOAT_TOKENS.iter().any(|t| trim.contains(*t)) {
                advisories.push(AdvisoryFinding {
                    file: rel_path.to_string(),
                    line: ln,
                    code: "DEFENSIVE-BLOAT".to_string(),
                    message: format!("Potential fallback/swallow bloat: `{trim}`"),
                });
            }
            if is_py
                && let Some(ident) = trim
                    .strip_prefix("def ")
                    .and_then(|r| r.split('(').next())
                    .map(str::trim)
                && scarf_ident_in_string_literal(ident, source)
            {
                advisories.push(AdvisoryFinding {
                    file: rel_path.to_string(),
                    line: ln,
                    code: "SCARF-PROTECTED".to_string(),
                    message: format!("Python symbol `{ident}` referenced as string literal"),
                });
            }
        }

        if dup_lines.contains(&ln) {
            if ln == *dup_lines.iter().next().unwrap_or(&ln) {
                hunk_idx += 1;
                stripped.push(StrippedHunk {
                    hunk_id: format!("t0-{hunk_idx}"),
                    file: rel_path.to_string(),
                    line_range: (ln, *dup_lines.iter().next_back().unwrap_or(&ln)),
                    category: "duplicate_test".to_string(),
                    lines_removed: dup_lines.len(),
                    snippet: line.trim().to_string(),
                });
            }
            continue;
        }
        if dead_if_lines.contains(&ln) {
            if ln == *dead_if_lines.iter().next().unwrap_or(&ln) {
                hunk_idx += 1;
                stripped.push(StrippedHunk {
                    hunk_id: format!("t0-{hunk_idx}"),
                    file: rel_path.to_string(),
                    line_range: (ln, *dead_if_lines.iter().next_back().unwrap_or(&ln)),
                    category: "dead_branch".to_string(),
                    lines_removed: dead_if_lines.len(),
                    snippet: line.trim().to_string(),
                });
            }
            continue;
        }

        let prev_has_attr = is_rust
            && i > 0
            && lines
                .get(i.saturating_sub(1))
                .is_some_and(|p| has_rust_blindspot_attr(p, is_lib_crate));
        if in_scope
            && !protected_ml.contains(&ln)
            && !(is_rust && (has_rust_blindspot_attr(line, is_lib_crate) || prev_has_attr))
        {
            let trim = line.trim();
            let is_line_comment =
                (trim.starts_with("//") && !trim.starts_with("///") && !trim.starts_with("//!"))
                    || (is_py && trim.starts_with('#'));
            if is_line_comment {
                let next_stmt = lines
                    .get(i + 1..)
                    .unwrap_or(&[])
                    .iter()
                    .find(|l| !l.trim().is_empty())
                    .copied()
                    .unwrap_or("");
                if is_meta_commentary(trim) {
                    hunk_idx += 1;
                    stripped.push(StrippedHunk {
                        hunk_id: format!("t0-{hunk_idx}"),
                        file: rel_path.to_string(),
                        line_range: (ln, ln),
                        category: "meta_comment".to_string(),
                        lines_removed: 1,
                        snippet: trim.to_string(),
                    });
                    continue;
                }
                if is_high_overlap_narration(trim, next_stmt) {
                    hunk_idx += 1;
                    stripped.push(StrippedHunk {
                        hunk_id: format!("t0-{hunk_idx}"),
                        file: rel_path.to_string(),
                        line_range: (ln, ln),
                        category: "narration_comment".to_string(),
                        lines_removed: 1,
                        snippet: trim.to_string(),
                    });
                    continue;
                }
            }
            if is_literal_dead_line(line) {
                if is_py && trim.eq_ignore_ascii_case("assert true") {
                    let prev_opens = i > 0
                        && lines
                            .get(i.saturating_sub(1))
                            .is_some_and(|p| p.trim_end().ends_with(':'));
                    let next_indent = lines
                        .get(i + 1)
                        .map_or(0, |n| n.len() - n.trim_start().len());
                    let cur_indent = line.len() - line.trim_start().len();
                    if prev_opens && next_indent < cur_indent {
                        let pad: String = line.chars().take_while(|c| c.is_whitespace()).collect();
                        kept.push(format!("{pad}pass"));
                        hunk_idx += 1;
                        stripped.push(StrippedHunk {
                            hunk_id: format!("t0-{hunk_idx}"),
                            file: rel_path.to_string(),
                            line_range: (ln, ln),
                            category: "dead_literal_or_tautology".to_string(),
                            lines_removed: 1,
                            snippet: trim.to_string(),
                        });
                        continue;
                    }
                }
                hunk_idx += 1;
                stripped.push(StrippedHunk {
                    hunk_id: format!("t0-{hunk_idx}"),
                    file: rel_path.to_string(),
                    line_range: (ln, ln),
                    category: "dead_literal_or_tautology".to_string(),
                    lines_removed: 1,
                    snippet: trim.to_string(),
                });
                continue;
            }
        }
        kept.push(line.to_string());
    }

    let mut after = kept.join(line_sep);
    if had_trailing_nl && !after.is_empty() {
        after.push_str(line_sep);
    }
    let churn = formatting_churn_percent(source, &after);
    if churn > 30 {
        advisories.push(AdvisoryFinding {
            file: rel_path.to_string(),
            line: 1,
            code: "CLEAN-005".to_string(),
            message: format!("Formatting-only churn detected ({churn}% of diff)"),
        });
    }
    Tier0FileOutput {
        lines_before: lines.len(),
        lines_after: kept.len(),
        after_source: after,
        stripped,
        advisories,
        formatting_churn_pct: churn,
    }
}
