//! Prose rules, rule validation and the small parsers they share.

use super::automaton::normalize_for_scan;
use super::compiler::{
    RuleCtx, extract_explicit_rule_body, parse_structured_numeric, parse_structured_rule_line,
    rule_violates_lockout, strip_leading_markdown_prefix, strip_trailing_surface,
};
use super::{CompiledPredicate, CompiledRule, RuleSurface};
pub(super) fn parse_owner_backtick_prose_rule(
    ctx: RuleCtx<'_>,
    raw_line: &str,
    default_surface: RuleSurface,
) -> Option<CompiledRule> {
    let trimmed = strip_leading_markdown_prefix(raw_line).trim();
    let open_idx = trimmed.find('`')?;
    let after_open = trimmed.get(open_idx + 1..)?;
    let close_rel = after_open.find('`')?;
    let needle = after_open.get(..close_rel)?.trim();
    if needle.chars().count() < 2 {
        return None;
    }
    let rest = after_open.get(close_rel + 1..)?.trim().to_ascii_lowercase();
    if !matches!(
        rest.as_str(),
        "" | "."
            | "in prose"
            | "in prose."
            | "in shell"
            | "in shell."
            | "in code"
            | "in code."
            | "in responses"
            | "in responses."
            | "in replies"
            | "in replies."
            | "in copy"
            | "in copy."
            | "in output"
            | "in output."
            | "in public copy"
            | "in public copy."
            | "manually"
            | "manually."
            | "directly"
            | "directly."
    ) {
        return None;
    }

    let before_low = trimmed.get(..open_idx)?.to_ascii_lowercase();
    let before_words: Vec<&str> = before_low
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '\'')
        .filter(|w| !w.is_empty())
        .collect();
    if before_words.len() < 2 {
        return None;
    }

    let mut matched_kind: Option<&str> = None;
    let max_idx = before_words.len();
    for start in (0..max_idx).rev() {
        let w = *before_words.get(start)?;
        let (verb_idx, ok_intro) = if w == "never" || w == "don't" || w == "dont" {
            (start + 1, true)
        } else if w == "do" && before_words.get(start + 1) == Some(&"not") {
            (start + 2, true)
        } else {
            (0, false)
        };
        if !ok_intro || verb_idx >= max_idx {
            continue;
        }
        let verb = *before_words.get(verb_idx)?;
        let gap = max_idx.saturating_sub(verb_idx + 1);
        let tail_ok = before_words
            .get(verb_idx + 1..)
            .unwrap_or(&[])
            .iter()
            .all(|t| {
                matches!(
                    *t,
                    "the"
                        | "any"
                        | "a"
                        | "command"
                        | "cmd"
                        | "word"
                        | "phrase"
                        | "term"
                        | "file"
                        | "path"
                        | "to"
                )
            });
        if gap <= 3 && tail_ok {
            matched_kind = Some(verb);
            break;
        }
    }

    let verb = matched_kind?;
    match verb {
        "run" | "execute" => {
            let tokens: Vec<String> = needle.split_whitespace().map(ToString::to_string).collect();
            if tokens.is_empty() {
                return None;
            }
            Some(ctx.rule(
                RuleSurface::ToolShell,
                format!("Never run `{needle}`"),
                CompiledPredicate::ForbidCommandPattern {
                    tokens,
                    exact_only: false,
                },
            ))
        }
        "edit" | "modify" | "touch" => Some(ctx.rule(
            RuleSurface::ToolFileWrite,
            format!("Never modify path matching `{needle}`"),
            CompiledPredicate::ForbidPathPrefix {
                path_fragment: needle.to_string(),
            },
        )),
        "use" | "say" | "write" | "output" => Some(ctx.rule(
            default_surface,
            format!("Never output `{needle}`"),
            CompiledPredicate::ForbidLiteral {
                needle: needle.to_string(),
                case_sensitive: false,
                word_boundary: true,
                code_exempt: true,
            },
        )),
        _ => None,
    }
}

const VALID_RULE_FORMS_HINT: &str = "Valid forms: `RULE: forbid-command <cmd>`, `RULE: forbid-path <path>`, `RULE: forbid <phrase>`, `RULE: forbid-tool <tool>`, `RULE: require-tool A before B`, `RULE: min|max <$amount> [unit usd|usd/yr|usd/mo] [subject <terms>]`, `RULE: forbid-punctuation <em-dash|en-dash|semicolon|exclamation|ellipsis>`, `RULE: forbid-parentheses`, `RULE: forbid-pronouns <list>`. Supported surfaces: `all_output`, `public_copy`, `tool_shell`, `tool_file_write`.";

/// Validates explicit `RULE:` lines before persisting to Strata, refusing invalid verbs,
/// bad numeric amounts/units, invalid surfaces like `tool_order` on text/numeric rules,
/// and agent lockout rules.
pub fn validate_rule_lines(content: &str) -> Result<(), String> {
    validate_rule_lines_with_authority_flag(content, true)
}

pub fn validate_rule_lines_with_authority(content: &str, tags: &[String]) -> Result<(), String> {
    let has_owner_tag = tags.iter().any(|t| super::is_authority_tag(t));
    validate_rule_lines_with_authority_flag(content, has_owner_tag)
}

pub(super) fn validate_rule_lines_with_authority_flag(
    content: &str,
    has_owner_tag: bool,
) -> Result<(), String> {
    let norm_content = normalize_for_scan(content, false);
    let probe_ctx = RuleCtx {
        memory_id: "validate",
        scope: "user",
        explicit_owner: true,
        created_at_ms: 0,
    };
    for raw_line in norm_content.lines() {
        let Some(body) = extract_explicit_rule_body(raw_line) else {
            continue;
        };
        let (core, surface) = strip_trailing_surface(body, RuleSurface::AllOutput);
        let low = core.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "min"
                | "max"
                | "forbid_below_usd"
                | "forbid-below-usd"
                | "forbid_above_usd"
                | "forbid-above-usd"
        ) {
            return Err(format!(
                "Invalid numeric RULE line `{raw_line}`: missing amount token. {VALID_RULE_FORMS_HINT}"
            ));
        }
        for num_kw in [
            "min ",
            "forbid_below_usd ",
            "forbid-below-usd ",
            "max ",
            "forbid_above_usd ",
            "forbid-above-usd ",
        ] {
            if low.starts_with(num_kw) {
                if surface == RuleSurface::ToolOrder {
                    return Err(format!(
                        "Invalid RULE line `{raw_line}`: `surface tool_order` is invalid for numeric rules. {VALID_RULE_FORMS_HINT}"
                    ));
                }
                let rest = core.get(num_kw.len()..).unwrap_or("").trim();
                let Some(first_tok) = rest.split_whitespace().next() else {
                    return Err(format!(
                        "Invalid numeric RULE line `{raw_line}`: missing amount token. {VALID_RULE_FORMS_HINT}"
                    ));
                };
                if parse_amount_token(first_tok).is_none() {
                    return Err(format!(
                        "Invalid numeric RULE line `{raw_line}`: non-finite or unparseable amount `{first_tok}`. {VALID_RULE_FORMS_HINT}"
                    ));
                }
                if parse_structured_numeric(probe_ctx, rest, false, surface).is_none() {
                    return Err(format!(
                        "Invalid numeric RULE line `{raw_line}`: only units `usd`, `usd/yr`, and `usd/mo` are supported. {VALID_RULE_FORMS_HINT}"
                    ));
                }
                break;
            }
        }
        let compiled = parse_structured_rule_line(probe_ctx, body, RuleSurface::AllOutput);
        let Some(rules) = compiled else {
            return Err(format!(
                "Unrecognized RULE syntax `{raw_line}`. {VALID_RULE_FORMS_HINT}"
            ));
        };
        for rule in &rules {
            rule_violates_lockout(rule, has_owner_tag)?;
        }
    }
    Ok(())
}

pub(super) fn parse_amount_token(tok: &str) -> Option<f64> {
    let trimmed = tok.trim().trim_start_matches('$');
    let without_period = trimmed
        .split('/')
        .next()
        .unwrap_or(trimmed)
        .trim_end_matches('+');
    let (num_part, mult) = if let Some(s) = without_period.strip_suffix(['k', 'K']) {
        (s, 1_000.0)
    } else if let Some(s) = without_period.strip_suffix(['m', 'M']) {
        (s, 1_000_000.0)
    } else {
        (without_period, 1.0)
    };
    num_part
        .chars()
        .filter(|&c| c != ',')
        .collect::<String>()
        .parse::<f64>()
        .ok() // SILENT-OK: text that is not a number is not an amount
        .map(|v| v * mult)
        .filter(|v| v.is_finite())
}

pub(super) fn push_unique_lower(vec: &mut Vec<String>, item: &str) {
    let clean = item.trim().to_ascii_lowercase();
    if !clean.is_empty() && !vec.contains(&clean) {
        vec.push(clean);
    }
}

pub(super) fn parse_structured_tool_targets(rhs: &str) -> (Vec<String>, Vec<String>) {
    let (mut gated_tools, mut gated_shell_verbs) = (Vec::new(), Vec::new());
    for raw in rhs.replace(" and ", ",").split([',', ';']) {
        let part = raw.trim().trim_matches(['"', '\'', '`']);
        if part.is_empty() {
            continue;
        }
        if let Some(verb) = part.to_ascii_lowercase().strip_prefix("shell:") {
            push_unique_lower(
                &mut gated_shell_verbs,
                verb.trim().trim_matches(['"', '\'', '`']),
            );
            continue;
        }
        for tok in part.split_whitespace() {
            let t = tok
                .trim_matches(['"', '\'', '`'])
                .to_ascii_lowercase()
                .replace('-', "_");
            match t.as_str() {
                "explore" | "exploration" | "search" => {
                    for g in ["grep", "glob"] {
                        push_unique_lower(&mut gated_tools, g);
                    }
                    for v in ["rg", "grep", "select-string", "findstr", "fd", "find"] {
                        push_unique_lower(&mut gated_shell_verbs, v);
                    }
                }
                "grep" | "grep_search" | "ripgrep" | "rg" => {
                    push_unique_lower(&mut gated_tools, "grep");
                    for v in ["rg", "grep", "select-string", "findstr"] {
                        push_unique_lower(&mut gated_shell_verbs, v);
                    }
                }
                "deploy" | "publish" => push_unique_lower(&mut gated_shell_verbs, &t),
                _ => push_unique_lower(&mut gated_tools, &t),
            }
        }
    }
    (gated_tools, gated_shell_verbs)
}
