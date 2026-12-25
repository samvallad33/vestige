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

fn strip_leading_markdown_prefix(mut s: &str) -> &str {
    loop {
        let before = s;
        s = s.trim_start();
        while let Some(rest) = s
            .strip_prefix('-')
            .or_else(|| s.strip_prefix('>'))
            .or_else(|| s.strip_prefix('+'))
        {
            s = rest.trim_start();
        }
        // Strip single `*` bullet followed by whitespace (avoid eating `**` bold prefix before check).
        if s.starts_with('*') && !s.starts_with("**") {
            s = s.get(1..).unwrap_or("").trim_start();
        }
        // Strip ordered list markers like `1. ` or `2) `.
        let digits = s.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits > 0
            && let Some(sep) = s.as_bytes().get(digits).copied()
            && matches!(sep, b'.' | b')')
            && s.as_bytes()
                .get(digits + 1)
                .is_some_and(|b| b.is_ascii_whitespace())
        {
            s = s.get(digits + 2..).unwrap_or("").trim_start();
        }
        if s == before {
            break;
        }
    }
    s
}

fn extract_explicit_rule_body(raw_line: &str) -> Option<&str> {
    let mut stripped = strip_leading_markdown_prefix(raw_line);
    stripped = stripped
        .strip_prefix("**")
        .or_else(|| stripped.strip_prefix("__"))
        .unwrap_or(stripped)
        .trim_start();
    if stripped.len() < 5 {
        return None;
    }
    let after_rule = if stripped
        .get(..5)
        .is_some_and(|h| h.eq_ignore_ascii_case("RULE:"))
    {
        stripped.get(5..)?
    } else if stripped
        .get(..4)
        .is_some_and(|h| h.eq_ignore_ascii_case("RULE"))
    {
        let after_word = stripped.get(4..)?.trim_start();
        let after_bold = after_word
            .strip_prefix("**")
            .or_else(|| after_word.strip_prefix("__"))
            .unwrap_or(after_word)
            .trim_start();
        after_bold.strip_prefix(':')?
    } else {
        return None;
    };
    let body = after_rule
        .trim_start()
        .trim_start_matches(['*', '_'])
        .trim();
    (!body.is_empty()).then_some(body)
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
    super::is_authority_tag(tag)
        || matches!(
            tag.trim().to_ascii_lowercase().as_str(),
            "writing-style" | "auto-reflex-directive"
        )
}

fn has_forbid_tag(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        t.trim()
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
    })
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
        super::is_authority_tag(t) || t.trim().eq_ignore_ascii_case("auto-reflex-directive")
    });
    let has_forbid_directive_tag = has_forbid_tag(tags);
    let is_quarantined = !has_owner_approval
        && tags.iter().any(|t| {
            matches!(
                t.to_ascii_lowercase().as_str(),
                "law-proposal" | "unverified" | "quarantined"
            )
        });
    if is_quarantined {
        return Vec::new();
    }

    let ctx = RuleCtx {
        memory_id,
        scope,
        explicit_owner: is_rule_node
            || has_forbid_directive_tag
            || tags.iter().any(|t| is_eligible_rule_tag(t)),
        created_at_ms,
    };

    let norm_content = normalize_for_scan(content, false);
    let global_surface = if tags
        .iter()
        .any(|t| t.trim().eq_ignore_ascii_case("public-copy-only"))
    {
        RuleSurface::PublicCopy
    } else {
        RuleSurface::AllOutput
    };
    let mut out = Vec::new();

    // Explicit `RULE:` lines compile on any non-quarantined node type.
    for raw_line in norm_content.lines() {
        if let Some(body) = extract_explicit_rule_body(raw_line) {
            if let Some(mut rules) = parse_structured_rule_line(ctx, body, global_surface) {
                out.append(&mut rules);
            }
            continue;
        }
        // Owner-approved plain imperative backtick lines compile even alongside explicit RULE: lines.
        if has_owner_approval
            && let Some(rule) = parse_owner_backtick_prose_rule(ctx, raw_line, global_surface)
        {
            out.push(rule);
        }
    }

    // `forbid:<phrase>` tags compile into real enforced `ForbidLiteral` rules.
    for tag in tags {
        let trimmed = tag.trim();
        if trimmed
            .get(..7)
            .is_some_and(|p| p.eq_ignore_ascii_case("forbid:"))
            && let Some(raw_phrase) = trimmed.get(7..).map(str::trim)
            && !raw_phrase.is_empty()
        {
            out.push(ctx.rule(
                global_surface,
                format!("Never output `{raw_phrase}`"),
                CompiledPredicate::ForbidLiteral {
                    needle: raw_phrase.to_string(),
                    case_sensitive: false,
                    word_boundary: true,
                    code_exempt: true,
                },
            ));
        }
    }

    // Enforce anti-lockout invariants even when replaying legacy memories:
    // never forbid recall/remember/causal_walk, and never forbid core tools without authority tag.
    let owner_tag_present = tags.iter().any(|t| super::is_authority_tag(t));
    out.retain(|r| !rule_violates_lockout(r, owner_tag_present).is_err());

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
        if surface == RuleSurface::ToolOrder {
            return None;
        }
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
        if surface == RuleSurface::ToolOrder {
            return None;
        }
        return Some(vec![ctx.rule(
            surface,
            "Never use parenthetical asides in prose",
            CompiledPredicate::ForbidParentheticalProse,
        )]);
    }

    if low.starts_with("forbid-pronouns ") {
        if surface == RuleSurface::ToolOrder {
            return None;
        }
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
            if surface == RuleSurface::ToolOrder {
                return None;
            }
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
    if surface == RuleSurface::ToolOrder {
        return None;
    }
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
            if !matches!(unit.as_str(), "usd" | "usd/yr" | "usd/mo") {
                return None;
            }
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
    if !matches!(unit.as_str(), "usd" | "usd/yr" | "usd/mo") {
        return None;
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

fn canonical_forbid_tool_key(raw: &str) -> String {
    let low = raw.trim().to_ascii_lowercase().replace('-', "_");
    let leaf = if let Some(rest) = low.strip_prefix("mcp__") {
        rest.split_once("__").map_or(rest, |(_, l)| l)
    } else if let Some(rest) = low.strip_prefix("vestige:") {
        rest
    } else if let Some(rest) = low.strip_prefix("vestige.") {
        rest
    } else {
        low.as_str()
    };
    leaf.to_string()
}

fn rule_violates_lockout(rule: &CompiledRule, has_owner_tag: bool) -> Result<(), String> {
    let CompiledPredicate::ForbidToolUse { tool_names, .. } = &rule.predicate else {
        return Ok(());
    };
    for raw_tool in tool_names {
        let key = canonical_forbid_tool_key(raw_tool);
        if matches!(key.as_str(), "remember" | "recall" | "causal_walk") {
            return Err(format!(
                "FORBIDDEN_RULE_LOCKOUT: no rule may forbid core Vestige tool `{raw_tool}` (`remember`, `recall`, `causal_walk` must remain callable)."
            ));
        }
        if !has_owner_tag
            && matches!(
                key.as_str(),
                "bash"
                    | "powershell"
                    | "pwsh"
                    | "edit"
                    | "write"
                    | "read"
                    | "grep"
                    | "glob"
                    | "agent"
                    | "task"
                    | "shell_command"
                    | "execute_bash"
                    | "run_commands"
                    | "write_file"
                    | "edit_file"
                    | "read_file"
            )
        {
            return Err(format!(
                "OWNER_APPROVAL_REQUIRED: only owner-tagged rules may forbid core tool `{raw_tool}`."
            ));
        }
    }
    Ok(())
}

fn parse_owner_backtick_prose_rule(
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

fn validate_rule_lines_with_authority_flag(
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
