//! Deterministic compiler from explicit structured `RULE:` syntax into executable
//! `CompiledRule` predicates (zero casual-prose auto-compilation, zero wordlists).

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::rules::automaton::normalize_for_scan;
use crate::rules::{CompiledPredicate, CompiledRule, RuleSurface};

#[derive(Clone, Copy)]
struct RuleCtx<'a> {
    memory_id: &'a str,
    scope: &'a str,
    explicit_owner: bool,
    created_at_ms: i64,
}

impl RuleCtx<'_> {
    fn rule(
        self,
        surface: RuleSurface,
        summary: impl Into<String>,
        predicate: CompiledPredicate,
    ) -> CompiledRule {
        let pred_json = serde_json::to_string(&predicate).unwrap_or_default();
        let mut h = Sha256::new();
        h.update(self.memory_id.as_bytes());
        h.update(b":");
        h.update(format!("{surface:?}").as_bytes());
        h.update(b":");
        h.update(pred_json.as_bytes());
        let mut hex = String::with_capacity(12);
        for b in h.finalize().iter().take(6) {
            let _ = write!(hex, "{b:02x}");
        }
        CompiledRule {
            rule_id: format!("rule-{hex}"),
            source_memory_id: self.memory_id.to_string(),
            surface,
            summary: summary.into(),
            predicate,
            scope: if self.scope.is_empty() {
                "user".into()
            } else {
                self.scope.to_string()
            },
            explicit_owner: self.explicit_owner,
            created_at_ms: self.created_at_ms,
        }
    }
}

fn extract_explicit_rule_body(raw_line: &str) -> Option<&str> {
    let stripped = raw_line
        .trim()
        .trim_start_matches(['-', '*', ' ', '\t'])
        .trim();
    if stripped.len() < 5 {
        return None;
    }
    let head = stripped.get(..5)?;
    if head.eq_ignore_ascii_case("RULE:") {
        let body = stripped.get(5..)?.trim();
        (!body.is_empty()).then_some(body)
    } else {
        None
    }
}

/// Returns `true` strictly when `prompt` declares at least one explicit `RULE:` line.
/// Casual conversational prose never auto-compiles into persistent rules.
pub fn is_imperative_directive_prompt(prompt: &str) -> bool {
    let norm = normalize_for_scan(prompt.trim(), false);
    let ctx = RuleCtx {
        memory_id: "probe",
        scope: "user",
        explicit_owner: true,
        created_at_ms: 0,
    };
    norm.lines()
        .filter_map(extract_explicit_rule_body)
        .any(|body| parse_structured_rule_line(ctx, body, RuleSurface::AllOutput).is_some())
}

fn is_eligible_rule_tag(tag: &str) -> bool {
    matches!(
        tag,
        "owner-directive"
            | "writing-style"
            | "standing-rule"
            | "hard-constraint"
            | "pinned"
            | "auto-reflex-directive"
    )
}

pub fn compile_memory_to_rules(
    memory_id: &str,
    content: &str,
    node_type: &str,
    tags: &[String],
    scope: &str,
    created_at_ms: i64,
) -> Vec<CompiledRule> {
    let is_rule_node = node_type.eq_ignore_ascii_case("rule");
    let has_owner_approval = tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "owner-directive" | "auto-reflex-directive" | "pinned"
        )
    });
    let is_quarantined = !has_owner_approval
        && tags.iter().any(|t| {
            matches!(
                t.to_ascii_lowercase().as_str(),
                "law-proposal" | "unverified" | "quarantined"
            )
        });
    if is_quarantined || (!is_rule_node && !tags.iter().any(|t| is_eligible_rule_tag(t))) {
        return Vec::new();
    }

    let ctx = RuleCtx {
        memory_id,
        scope,
        explicit_owner: is_rule_node || tags.iter().any(|t| is_eligible_rule_tag(t)),
        created_at_ms,
    };

    let norm_content = normalize_for_scan(content, false);
    let global_surface = if tags.iter().any(|t| t == "public-copy-only") {
        RuleSurface::PublicCopy
    } else {
        RuleSurface::AllOutput
    };
    let mut out = Vec::new();

    // Compile strictly from explicit `RULE:` lines; casual prose compiles to 0 rules.
    for raw_line in norm_content.lines() {
        if let Some(body) = extract_explicit_rule_body(raw_line)
            && let Some(mut rules) = parse_structured_rule_line(ctx, body, global_surface)
        {
            out.append(&mut rules);
        }
    }

    // Explicit owner-approved backtick directive fallback: e.g.
    // `Never use \`token\` in prose.` with `owner-directive` / `pinned` approval tags.
    if out.is_empty() && has_owner_approval && !is_quarantined {
        for raw_line in norm_content.lines() {
            if let Some(rule) = parse_owner_backtick_prose_rule(ctx, raw_line, global_surface) {
                out.push(rule);
            }
        }
    }

    let (mut seen, mut deduped) = (Vec::with_capacity(out.len()), Vec::with_capacity(out.len()));
    for r in out {
        if !seen.contains(&r.rule_id) {
            seen.push(r.rule_id.clone());
            deduped.push(r);
        }
    }
    deduped
}

fn strip_trailing_surface(body: &str, default_surface: RuleSurface) -> (&str, RuleSurface) {
    let trimmed = body.trim();
    let lower = trimmed.to_ascii_lowercase();
    for (tag, surf) in [
        ("surface all_output", RuleSurface::AllOutput),
        ("surface public_copy", RuleSurface::PublicCopy),
        ("surface tool_shell", RuleSurface::ToolShell),
        ("surface tool_file_write", RuleSurface::ToolFileWrite),
        ("surface tool_order", RuleSurface::ToolOrder),
    ] {
        if let Some(pos) = lower.rfind(tag) {
            return (trimmed.get(..pos).unwrap_or(trimmed).trim(), surf);
        }
    }
    (trimmed, default_surface)
}

fn parse_structured_rule_line(
    ctx: RuleCtx<'_>,
    body: &str,
    default_surface: RuleSurface,
) -> Option<Vec<CompiledRule>> {
    let (core, surface) = strip_trailing_surface(body, default_surface);
    let low = core.to_ascii_lowercase();

    if low.starts_with("forbid-punctuation ") {
        let arg = core.get(19..).unwrap_or("").trim().to_ascii_lowercase();
        let (cp, name) = match arg.as_str() {
            "em-dash" | "em_dash" | "mdash" => ('\u{2014}', "em-dash"),
            "en-dash" | "en_dash" | "ndash" => ('\u{2013}', "en-dash"),
            "semicolon" => (';', "semicolon"),
            "exclamation" => ('!', "exclamation"),
            "ellipsis" => ('\u{2026}', "ellipsis"),
            _ => return None,
        };
        return Some(vec![ctx.rule(
            surface,
            format!("Never use {name} punctuation"),
            CompiledPredicate::ForbidPunctuation {
                codepoint: cp,
                name: name.to_string(),
                prose_only: true,
            },
        )]);
    }

    if low.starts_with("forbid-parentheses") {
        return Some(vec![ctx.rule(
            surface,
            "Never use parenthetical asides in prose",
            CompiledPredicate::ForbidParentheticalProse,
        )]);
    }

    if low.starts_with("forbid-pronouns ") {
        let pronouns: Vec<String> = core
            .get(16..)
            .unwrap_or("")
            .split([',', ' '])
            .map(|s| s.trim().trim_matches(['"', '\'']).to_ascii_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if !pronouns.is_empty() {
            let eff_surf = if surface == RuleSurface::AllOutput {
                RuleSurface::PublicCopy
            } else {
                surface
            };
            let joined = pronouns.join(", ");
            return Some(vec![ctx.rule(
                eff_surf,
                format!("Forbid pronouns [{joined}]"),
                CompiledPredicate::ForbidPronounSet { pronouns },
            )]);
        }
    }

    for (cmd_kw, exact_only) in [("forbid-exact-command ", true), ("forbid-command ", false)] {
        if low.starts_with(cmd_kw) {
            let cmd_text = unquote_rest(core.get(cmd_kw.len()..).unwrap_or("").trim());
            let tokens: Vec<String> = cmd_text
                .split_whitespace()
                .map(ToString::to_string)
                .collect();
            if !tokens.is_empty() {
                return Some(vec![ctx.rule(
                    RuleSurface::ToolShell,
                    format!("Never run `{cmd_text}`"),
                    CompiledPredicate::ForbidCommandPattern { tokens, exact_only },
                )]);
            }
        }
    }

    if low.starts_with("require-tool ") {
        let spec = core.get(13..).unwrap_or("").trim();
        if let Some(before_pos) = spec.to_ascii_lowercase().find(" before ") {
            let req = spec
                .get(..before_pos)
                .unwrap_or("")
                .trim()
                .trim_matches(['"', '\'', '`'])
                .to_ascii_lowercase()
                .replace('-', "_");
            let rhs = spec.get(before_pos + 8..).unwrap_or("").trim();
            let (gated_tools, gated_shell_verbs) = parse_structured_tool_targets(rhs);
            if !req.is_empty() && (!gated_tools.is_empty() || !gated_shell_verbs.is_empty()) {
                return Some(vec![ctx.rule(
                    RuleSurface::ToolOrder,
                    format!("Always call `{req}` before gated operations"),
                    CompiledPredicate::RequireToolBefore {
                        required_tool: req,
                        gated_tools,
                        gated_shell_verbs,
                    },
                )]);
            }
        }
    }

    if low.starts_with("forbid-tool ") {
        let rhs = core.get(12..).unwrap_or("").trim();
        let (tool_names, shell_verbs) = parse_structured_tool_targets(rhs);
        if !tool_names.is_empty() || !shell_verbs.is_empty() {
            return Some(vec![ctx.rule(
                RuleSurface::ToolOrder,
                format!("Never invoke `{rhs}`"),
                CompiledPredicate::ForbidToolUse {
                    tool_names,
                    shell_verbs,
                },
            )]);
        }
    }

    if low.starts_with("forbid-path ") {
        let frag = unquote_rest(core.get(12..).unwrap_or("").trim());
        if !frag.is_empty() {
            return Some(vec![ctx.rule(
                RuleSurface::ToolFileWrite,
                format!("Never modify path matching `{frag}`"),
                CompiledPredicate::ForbidPathPrefix {
                    path_fragment: frag.to_string(),
                },
            )]);
        }
    }

    for (num_kw, is_floor) in [
        ("min ", true),
        ("forbid_below_usd ", true),
        ("forbid-below-usd ", true),
        ("max ", false),
        ("forbid_above_usd ", false),
        ("forbid-above-usd ", false),
    ] {
        if low.starts_with(num_kw)
            && let Some(rule) = parse_structured_numeric(
                ctx,
                core.get(num_kw.len()..).unwrap_or("").trim(),
                is_floor,
                surface,
            )
        {
            return Some(vec![rule]);
        }
    }

    for (kw, wb, cs, ce) in [
        ("forbid-raw ", false, false, false),
        ("forbid-exact ", true, true, true),
        ("forbid-ci ", false, false, true),
        ("forbid-word ", true, false, true),
        ("forbid ", true, false, true),
    ] {
        if low.starts_with(kw) {
            let needle = unquote_rest(core.get(kw.len()..).unwrap_or("").trim()).to_string();
            if !needle.is_empty() {
                return Some(vec![ctx.rule(
                    surface,
                    format!("Never output `{needle}`"),
                    CompiledPredicate::ForbidLiteral {
                        needle,
                        case_sensitive: cs,
                        word_boundary: wb,
                        code_exempt: ce,
                    },
                )]);
            }
            break;
        }
    }
    None
}

fn parse_structured_numeric(
    ctx: RuleCtx<'_>,
    rest: &str,
    is_floor: bool,
    surface: RuleSurface,
) -> Option<CompiledRule> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let first_tok = *toks.first()?;
    let val = parse_amount_token(first_tok)?;
    let inferred_unit = if first_tok.to_ascii_lowercase().ends_with("/mo") {
        "usd/mo"
    } else {
        "usd/yr"
    };
    let (mut unit, mut subject_terms, mut i) = (inferred_unit.to_string(), Vec::new(), 1usize);
    while let Some(tok) = toks.get(i) {
        let t = tok.to_ascii_lowercase();
        if t == "unit"
            && let Some(nxt) = toks.get(i + 1)
        {
            unit = nxt.to_ascii_lowercase();
            i += 2;
        } else if t == "subject"
            && let Some(nxt) = toks.get(i + 1)
        {
            subject_terms.extend(
                nxt.split(',')
                    .map(|s| s.trim().to_ascii_lowercase())
                    .filter(|s| !s.is_empty()),
            );
            i += 2;
        } else {
            i += 1;
        }
    }
    let (pred, cmp_word) = if is_floor {
        (
            CompiledPredicate::NumericFloor {
                subject_terms,
                min_value: val,
                unit: unit.clone(),
            },
            "below",
        )
    } else {
        (
            CompiledPredicate::NumericCeiling {
                subject_terms,
                max_value: val,
                unit: unit.clone(),
            },
            "above",
        )
    };
    Some(ctx.rule(surface, format!("Never {cmp_word} {val} {unit}"), pred))
}

fn unquote_rest(s: &str) -> &str {
    let t = s.trim();
    ['"', '\'', '`']
        .into_iter()
        .find_map(|q| t.strip_prefix(q).and_then(|r| r.strip_suffix(q)))
        .unwrap_or(t)
}

fn parse_owner_backtick_prose_rule(
    ctx: RuleCtx<'_>,
    raw_line: &str,
    default_surface: RuleSurface,
) -> Option<CompiledRule> {
    let trimmed = raw_line
        .trim()
        .trim_start_matches(['-', '*', ' ', '\t'])
        .trim();
    if trimmed.len() < 12 {
        return None;
    }
    let prefix = trimmed.get(..10)?;
    if !prefix.eq_ignore_ascii_case("never use ") {
        return None;
    }
    let after_prefix = trimmed.get(10..)?.trim_start();
    let after_open = after_prefix.strip_prefix('`')?;
    let close_idx = after_open.find('`')?;
    let needle = after_open.get(..close_idx)?.trim();
    if needle.chars().count() < 2 {
        return None;
    }
    let rest = after_open.get(close_idx + 1..)?.trim().to_ascii_lowercase();
    if !matches!(rest.as_str(), "" | "." | "in prose" | "in prose.") {
        return None;
    }
    Some(ctx.rule(
        default_surface,
        format!("Never use `{needle}`"),
        CompiledPredicate::ForbidLiteral {
            needle: needle.to_string(),
            case_sensitive: false,
            word_boundary: true,
            code_exempt: true,
        },
    ))
}

/// Validates explicit `RULE:` numeric lines (`min`/`max`/`forbid_below_usd`/`forbid_above_usd`),
/// rejecting `NaN`, `Inf`, `-Inf`, missing, or unparseable amount tokens.
pub fn validate_rule_lines(content: &str) -> Result<(), String> {
    let norm_content = normalize_for_scan(content, false);
    for raw_line in norm_content.lines() {
        let Some(body) = extract_explicit_rule_body(raw_line) else {
            continue;
        };
        let (core, _) = strip_trailing_surface(body, RuleSurface::AllOutput);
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
                "Invalid numeric RULE line `{raw_line}`: missing amount token"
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
                let rest = core.get(num_kw.len()..).unwrap_or("").trim();
                let Some(first_tok) = rest.split_whitespace().next() else {
                    return Err(format!(
                        "Invalid numeric RULE line `{raw_line}`: missing amount token"
                    ));
                };
                if parse_amount_token(first_tok).is_none() {
                    return Err(format!(
                        "Invalid numeric RULE line `{raw_line}`: non-finite or unparseable amount `{first_tok}`"
                    ));
                }
                break;
            }
        }
    }
    Ok(())
}

fn parse_amount_token(tok: &str) -> Option<f64> {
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
        .ok()
        .map(|v| v * mult)
        .filter(|v| v.is_finite())
}

fn push_unique_lower(vec: &mut Vec<String>, item: &str) {
    let clean = item.trim().to_ascii_lowercase();
    if !clean.is_empty() && !vec.contains(&clean) {
        vec.push(clean);
    }
}

fn parse_structured_tool_targets(rhs: &str) -> (Vec<String>, Vec<String>) {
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
