//! Deterministic compiler from natural-English owner directives and structured
//! `RULE:` syntax into executable `CompiledRule` predicates.

use std::fmt::Write as _;

use sha2::{Digest, Sha256};

use crate::rules::automaton::normalize_for_scan;
use crate::rules::{CompiledPredicate, CompiledRule, RuleSurface};

const PROHIBITION_LEADS: &[&str] = &["never", "forbid", "ban", "avoid"];

// hardcode-scan: protocol — tags that mark rule/directive memories eligible for compiler intake
const COMPILE_ELIGIBLE_TAGS: &[&str] = &[
    "owner-directive",
    "writing-style",
    "standing-rule",
    "hard-constraint",
    "pinned",
];

// hardcode-scan: closed-class — explicit rule header lead-ins for imperative directive classification
const EXPLICIT_DIRECTIVE_LEADS: &[&str] = &[
    "rule:",
    "invariant:",
    "owner directive",
    "hard rule",
    "standing rule",
    "from now on",
    "going forward",
    "remember this:",
    "remember that:",
    "decision:",
];

// hardcode-scan: closed-class — clause-initial agent-directed imperative verbs/prohibitions
const IMPERATIVE_STARTS: &[&str] = &[
    "never use",
    "never say",
    "never write",
    "never run",
    "never execute",
    "never skip",
    "never push",
    "never publish",
    "never recommend",
    "never suggest",
    "never price",
    "never quote",
    "never pitch",
    "never add",
    "never include",
    "never touch",
    "never edit",
    "never modify",
    "never delete",
    "never mention",
    "do not use",
    "do not say",
    "do not run",
    "do not push",
    "don't use",
    "don't say",
    "don't ever",
    "always run",
    "always verify",
    "always use",
    "always include",
    "always call",
    "always check",
    "always inspect",
    "always start",
    "always invoke",
    "always curate",
    "always anchor",
    "always remember",
    "never call",
    "never search",
    "never grep",
    "never explore",
    "never read",
    "never deploy",
    "never bypass",
    "never guess",
    "do not edit",
    "do not search",
    "do not grep",
    "do not explore",
    "do not deploy",
    "do not read",
    "do not call",
    "don't edit",
    "don't search",
    "don't grep",
    "don't explore",
    "don't deploy",
    "don't read",
    "don't call",
    "must never",
    "must always",
];

// hardcode-scan: closed-class — casual first-person narration or frustration (never auto-pinned)
const NON_DIRECTIVE_PATTERNS: &[&str] = &[
    "i will never",
    "i'll never",
    "we will never",
    "so we never",
    "so i never",
    "you never",
    "never works",
    "never working",
    "never work",
    "never calling",
    "never passive",
    "never forgets",
    "always broken",
    "were always broken",
    "throw it away",
    "never listened",
    "won't listen",
    "aren't listening",
    "are you kidding",
    "admit defeat",
    "delete vestige",
    "uninstall",
    "slopping",
    "infinitely broken",
    "completely broken",
    "vestige is dead",
    "vestige is so dead",
    "lying to me",
    "lied to me",
    "zero progress",
    "fuck",
    "fucking",
];

// hardcode-scan: closed-class — pronouns excluded from natural-English proper-noun channel extraction
const CAPITALIZED_STOP_WORDS: &[&str] = &[
    "i",
    "the",
    "a",
    "an",
    "and",
    "or",
    "in",
    "on",
    "to",
    "for",
    "of",
    "by",
    "at",
    "with",
    "never",
    "always",
    "owner",
    "directive",
    "rule",
    "hard",
    "from",
    "now",
    "going",
    "forward",
    "must",
    "not",
    "do",
    "any",
    "all",
];

// hardcode-scan: protocol (Vestige fixed 6-tool MCP protocol surface)
const KNOWN_VESTIGE_ORDER_TOOLS: &[(&str, &str)] = &[
    ("causal_walk", "causal_walk"),
    ("causal walk", "causal_walk"),
    ("precedent", "precedent"),
    ("session", "session"),
    ("curate", "curate"),
    ("remember", "remember"),
    ("recall", "recall"),
];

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

    fn push(
        self,
        out: &mut Vec<CompiledRule>,
        surface: RuleSurface,
        summary: impl Into<String>,
        predicate: CompiledPredicate,
    ) {
        out.push(self.rule(surface, summary, predicate));
    }
}

pub fn is_imperative_directive_prompt(prompt: &str) -> bool {
    let trimmed = prompt.trim();
    if trimmed.chars().count() < 16 {
        return false;
    }
    let norm = normalize_for_scan(trimmed, true);
    if EXPLICIT_DIRECTIVE_LEADS
        .iter()
        .any(|lead| contains_clause_lead(&norm, lead))
    {
        return !trimmed.ends_with('?') && !has_non_directive_frustration(&norm);
    }
    if trimmed.contains('?') || NON_DIRECTIVE_PATTERNS.iter().any(|p| norm.contains(p)) {
        return false;
    }
    split_clauses(&normalize_for_scan(trimmed, false))
        .into_iter()
        .any(|clause| {
            let clean = clause
                .trim()
                .to_ascii_lowercase()
                .trim_start_matches(|c: char| !c.is_alphabetic())
                .to_string();
            IMPERATIVE_STARTS
                .iter()
                .any(|start| clean.starts_with(start))
        })
}

fn contains_clause_lead(norm_lower: &str, lead: &str) -> bool {
    let mut off = 0usize;
    while let Some(pos) = norm_lower.get(off..).and_then(|sub| sub.find(lead)) {
        let abs = off + pos;
        if abs == 0
            || norm_lower
                .get(..abs)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !c.is_alphanumeric())
        {
            return true;
        }
        off = abs + lead.len();
    }
    false
}

fn has_non_directive_frustration(norm_lower: &str) -> bool {
    let is_explicit = norm_lower.lines().any(|l| {
        l.trim_start_matches(['-', '*', ' ', '\t'])
            .starts_with("rule:")
    }) || norm_lower.starts_with("from now on")
        || norm_lower.starts_with("owner directive");
    !is_explicit
        && NON_DIRECTIVE_PATTERNS
            .iter()
            .any(|p| norm_lower.contains(p))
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
    if is_quarantined
        || (!is_rule_node
            && !tags
                .iter()
                .any(|t| COMPILE_ELIGIBLE_TAGS.contains(&t.as_str())))
    {
        return Vec::new();
    }

    let ctx = RuleCtx {
        memory_id,
        scope,
        explicit_owner: is_rule_node
            || tags.iter().any(|t| {
                matches!(
                    t.as_str(),
                    "owner-directive"
                        | "auto-reflex-directive"
                        | "standing-rule"
                        | "hard-constraint"
                        | "writing-style"
                )
            }),
        created_at_ms,
    };

    let norm_content = normalize_for_scan(content, false);
    let global_surface = if tags.iter().any(|t| t == "public-copy-only") {
        RuleSurface::PublicCopy
    } else {
        RuleSurface::AllOutput
    };
    let mut out = Vec::new();

    for raw_line in norm_content.lines() {
        let stripped = raw_line.trim().trim_start_matches(['-', '*', ' ']).trim();
        if let Some(rest_idx) = stripped.to_ascii_uppercase().find("RULE:") {
            let body = stripped.get(rest_idx + 5..).unwrap_or("").trim();
            if let Some(mut rules) = parse_structured_rule_line(ctx, body, global_surface) {
                out.append(&mut rules);
            }
        }
    }

    let has_natural_header = is_rule_node
        || tags.iter().any(|t| {
            matches!(
                t.as_str(),
                "owner-directive" | "writing-style" | "standing-rule" | "hard-constraint"
            )
        });
    if has_natural_header || is_imperative_directive_prompt(&norm_content) {
        for clause in split_clauses(&norm_content) {
            let trimmed = clause.trim();
            if trimmed.len() >= 10 {
                let surface = infer_clause_surface(trimmed, global_surface);
                extract_natural_clause_rules(ctx, trimmed, surface, &mut out);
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

fn infer_clause_surface(clause: &str, default_surface: RuleSurface) -> RuleSurface {
    let low = clause.to_ascii_lowercase();
    let any_of = |pats: &[&str]| pats.iter().any(|p| low.contains(p));
    if any_of(&["any response", "any reply", "every response", "anywhere"]) {
        RuleSurface::AllOutput
    } else if any_of(&[
        "public copy",
        "outreach",
        "draft",
        "pr body",
        "pull request",
        "release notes",
        "public repo",
        "readme",
    ]) {
        RuleSurface::PublicCopy
    } else if any_of(&[
        "never run",
        "never execute",
        "do not run",
        "never push",
        "shell command",
    ]) {
        RuleSurface::ToolShell
    } else if any_of(&[
        "never edit",
        "never touch",
        "never modify",
        "never overwrite",
    ]) {
        RuleSurface::ToolFileWrite
    } else {
        default_surface
    }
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

    if low.starts_with("forbid-command ") {
        let cmd_text = unquote_rest(core.get(15..).unwrap_or("").trim());
        let tokens: Vec<String> = cmd_text
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        if !tokens.is_empty() {
            return Some(vec![ctx.rule(
                RuleSurface::ToolShell,
                format!("Never run `{cmd_text}`"),
                CompiledPredicate::ForbidCommandPattern {
                    tokens,
                    exact_only: false,
                },
            )]);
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

    if (low.starts_with("min ") || low.starts_with("max "))
        && let Some(rule) = parse_structured_numeric(
            ctx,
            core.get(4..).unwrap_or("").trim(),
            low.starts_with("min "),
            surface,
        )
    {
        return Some(vec![rule]);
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
    let val = parse_amount_token(toks.first()?)?;
    let (mut unit, mut subject_terms, mut i) = ("usd/yr".to_string(), Vec::new(), 1usize);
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

fn extract_natural_clause_rules(
    ctx: RuleCtx<'_>,
    clause: &str,
    surface: RuleSurface,
    out: &mut Vec<CompiledRule>,
) {
    let low = clause.to_ascii_lowercase();
    let has_prohibition = PROHIBITION_LEADS
        .iter()
        .any(|k| contains_clause_lead(&low, k))
        || ["do not ", "don't ", "must not ", "zero "]
            .iter()
            .any(|k| low.contains(k));

    let has_tool_order = detect_vestige_tool_in_slice(&low).is_some()
        && [" before ", " without ", " until ", " unless "]
            .iter()
            .any(|c| low.contains(c));
    if !has_prohibition
        && !has_tool_order
        && !low.contains("minimum ")
        && !low.contains("at least ")
        && !low.contains("first-person singular")
    {
        return;
    }

    if extract_natural_tool_order_rule(ctx, &low, has_prohibition, out)
        || (has_prohibition && extract_natural_forbid_tool_rule(ctx, clause, &low, out))
    {
        return;
    }

    if has_prohibition {
        for (cues, cp, name) in [
            (&["em-dash", "em dash", "mdash"][..], '\u{2014}', "em-dash"),
            (&["en-dash", "en dash", "ndash"][..], '\u{2013}', "en-dash"),
        ] {
            if cues.iter().any(|c| low.contains(c)) {
                ctx.push(
                    out,
                    surface,
                    format!("Never use {name} punctuation in prose"),
                    CompiledPredicate::ForbidPunctuation {
                        codepoint: cp,
                        name: name.into(),
                        prose_only: true,
                    },
                );
            }
        }
        if ["parenthes", "parenthet", "write ()", "use ()"]
            .iter()
            .any(|c| low.contains(c))
        {
            ctx.push(
                out,
                surface,
                "Never use parenthetical asides in prose",
                CompiledPredicate::ForbidParentheticalProse,
            );
        }
    }

    if low.contains("first-person singular") || low.contains("first person singular") {
        ctx.push(
            out,
            RuleSurface::PublicCopy,
            "Use first-person singular (never plural \"we\"/\"our\") in copy",
            CompiledPredicate::ForbidPronounSet {
                // hardcode-scan: closed-class — English first-person plural pronouns
                pronouns: ["we", "our", "ours", "us", "ourselves"]
                    .into_iter()
                    .map(String::from)
                    .collect(),
            },
        );
    }

    if has_prohibition
        && ["never run ", "never execute ", "do not run "]
            .iter()
            .any(|v| low.contains(v))
    {
        for (open_byte, quoted) in extract_quoted_spans_with_offsets(clause) {
            let tokens: Vec<String> = quoted.split_whitespace().map(ToString::to_string).collect();
            if !tokens.is_empty() {
                let before_low = clause
                    .get(..open_byte)
                    .unwrap_or("")
                    .trim_end()
                    .to_ascii_lowercase();
                let exact_only = ["plain", "bare", "unscoped", "unfiltered"]
                    .iter()
                    .any(|kw| {
                        before_low.strip_suffix(kw).is_some_and(|head| {
                            head.chars()
                                .next_back()
                                .is_none_or(|c| !c.is_alphanumeric())
                        })
                    });
                ctx.push(
                    out,
                    RuleSurface::ToolShell,
                    format!("Never execute `{quoted}`"),
                    CompiledPredicate::ForbidCommandPattern { tokens, exact_only },
                );
            }
        }
    } else if has_prohibition
        && let Some(pos) = low.find("never push to ")
        && let Some(target) = clause
            .get(pos + 14..)
            .unwrap_or("")
            .split_whitespace()
            .next()
    {
        let clean =
            target.trim_matches(|c: char| !c.is_alphanumeric() && !matches!(c, '/' | '-' | '_'));
        if !clean.is_empty() {
            ctx.push(
                out,
                RuleSurface::ToolShell,
                format!("Never git push to `{clean}`"),
                CompiledPredicate::ForbidCommandPattern {
                    tokens: vec!["git".into(), "push".into(), clean.to_string()],
                    exact_only: false,
                },
            );
        }
    }

    if has_prohibition
        && [
            "never edit ",
            "never touch ",
            "never modify ",
            "never overwrite ",
            "do not edit ",
        ]
        .iter()
        .any(|v| low.contains(v))
    {
        for tok in clause.split_whitespace() {
            let clean = tok.trim_matches(['"', '\'', '`', ',', ';']);
            if (clean.contains(['/', '\\']) || clean.starts_with('.'))
                && clean.len() >= 3
                && !clean.starts_with("http")
            {
                ctx.push(
                    out,
                    RuleSurface::ToolFileWrite,
                    format!("Never modify path `{clean}`"),
                    CompiledPredicate::ForbidPathPrefix {
                        path_fragment: clean.replace('\\', "/"),
                    },
                );
            }
        }
    }

    if let Some((bound, unit, is_floor)) = extract_numeric_constraint(clause) {
        let subjects = extract_subject_terms(clause);
        let (pred, label) = if is_floor {
            (
                CompiledPredicate::NumericFloor {
                    subject_terms: subjects,
                    min_value: bound,
                    unit: unit.clone(),
                },
                "below",
            )
        } else {
            (
                CompiledPredicate::NumericCeiling {
                    subject_terms: subjects,
                    max_value: bound,
                    unit: unit.clone(),
                },
                "above",
            )
        };
        ctx.push(
            out,
            surface,
            format!("Never quote {label} ${bound:.0} {unit}"),
            pred,
        );
    }

    let is_literal_ban = [
        "use the word",
        "use words",
        "use the phrase",
        "never use ",
        "never say ",
        "never write ",
        "never mention ",
        "never recommend ",
        "never suggest ",
        "never include ",
        "do not use ",
        "don't use ",
        "forbid ",
        "ban ",
    ]
    .iter()
    .any(|v| low.contains(v));

    if has_prohibition
        && is_literal_ban
        && !low.contains("never run ")
        && !low.contains("never execute ")
    {
        let quoted: Vec<String> = extract_quoted_spans_with_offsets(clause)
            .into_iter()
            .map(|(_, s)| s)
            .collect();
        for q in &quoted {
            let trimmed = q.trim();
            if !trimmed.is_empty()
                && trimmed != "()"
                && !trimmed.starts_with('$')
                && trimmed.len() <= 64
                && trimmed.chars().any(char::is_alphanumeric)
            {
                ctx.push(
                    out,
                    surface,
                    format!("Never use `{trimmed}`"),
                    CompiledPredicate::ForbidLiteral {
                        needle: trimmed.to_string(),
                        case_sensitive: false,
                        word_boundary: true,
                        code_exempt: true,
                    },
                );
            }
        }
        for verb in [
            "never recommend ",
            "never suggest ",
            "do not recommend ",
            "never mention ",
        ] {
            if let Some(pos) = low.find(verb)
                && let Some(tail) = clause.get(pos + verb.len()..)
            {
                for target in extract_capitalized_targets(tail) {
                    if !quoted.iter().any(|q| q.eq_ignore_ascii_case(&target)) {
                        ctx.push(
                            out,
                            surface,
                            format!("Never reference `{target}`"),
                            CompiledPredicate::ForbidLiteral {
                                needle: target,
                                case_sensitive: false,
                                word_boundary: true,
                                code_exempt: true,
                            },
                        );
                    }
                }
            }
        }
    }
}

fn split_clauses(text: &str) -> Vec<&str> {
    let (mut clauses, mut start, mut in_quotes, mut i) = (Vec::new(), 0usize, false, 0usize);
    let bytes = text.as_bytes();
    while i < bytes.len() {
        let ch = text.get(i..).and_then(|s| s.chars().next()).unwrap_or(' ');
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            let is_dot_break = ch == '.'
                && text
                    .get(i + 1..)
                    .and_then(|s| s.chars().next())
                    .is_none_or(char::is_whitespace);
            if ch == '\n' || ch == ';' || is_dot_break {
                if let Some(seg) = text.get(start..i) {
                    clauses.push(seg);
                }
                start = i + ch.len_utf8();
            }
        }
        i += ch.len_utf8();
    }
    if let Some(tail) = text.get(start..).filter(|s| !s.is_empty()) {
        clauses.push(tail);
    }
    let mut refined = Vec::with_capacity(clauses.len());
    for c in clauses {
        split_compound_imperative_clause(c, &mut refined);
    }
    refined
}

fn split_compound_imperative_clause<'a>(clause: &'a str, out: &mut Vec<&'a str>) {
    let low = clause.to_ascii_lowercase();
    let bytes = clause.as_bytes();
    let (mut in_quotes, mut start, mut i) = (false, 0usize, 0usize);
    while i < bytes.len() {
        let ch = clause
            .get(i..)
            .and_then(|s| s.chars().next())
            .unwrap_or(' ');
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes
            && i > start
            && let Some(tail) = low.get(i..)
            && let Some(skip) = [
                (", and never ", 6usize),
                (", never ", 2),
                (" and never ", 5),
                (", do not ", 2),
                (" and do not ", 5),
                (", don't ", 2),
            ]
            .into_iter()
            .find_map(|(pat, sk)| tail.starts_with(pat).then_some(sk))
        {
            let left = clause.get(start..i).unwrap_or("").trim();
            if !left.is_empty() {
                out.push(left);
            }
            start = i + skip;
            i = start;
            continue;
        }
        i += ch.len_utf8();
    }
    let tail = clause.get(start..).unwrap_or("").trim();
    if !tail.is_empty() {
        out.push(tail);
    }
}

fn extract_quoted_spans_with_offsets(s: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0usize;
    while let Some(&(open_byte, q)) = chars.get(i) {
        if matches!(q, '"' | '\'' | '`') {
            if q == '\''
                && i > 0
                && chars
                    .get(i - 1)
                    .is_some_and(|&(_, prev)| prev.is_ascii_alphabetic())
            {
                i += 1;
                continue;
            }
            if let Some(j) = chars
                .get(i + 1..)
                .and_then(|r| r.iter().position(|&(_, c)| c == q))
            {
                let end_idx = i + 1 + j;
                let start_byte = open_byte + q.len_utf8();
                if let Some(&(end_byte, _)) = chars.get(end_idx)
                    && end_byte > start_byte
                    && let Some(inner) = s.get(start_byte..end_byte)
                {
                    out.push((open_byte, inner.to_string()));
                }
                i = end_idx + 1;
                continue;
            }
        }
        i += 1;
    }
    out
}

fn unquote_rest(s: &str) -> &str {
    let t = s.trim();
    ['"', '\'', '`']
        .into_iter()
        .find_map(|q| t.strip_prefix(q).and_then(|r| r.strip_suffix(q)))
        .unwrap_or(t)
}

fn extract_capitalized_targets(tail: &str) -> Vec<String> {
    let mut iter = tail.split_whitespace().peekable();
    if iter.peek().is_some_and(|first| {
        matches!(
            first
                .trim_matches([',', '.', ';', ':'])
                .to_ascii_lowercase()
                .as_str(),
            "on" | "to" | "via" | "at" | "the"
        )
    }) {
        iter.next();
    }
    if !iter.peek().is_some_and(|head| {
        head.trim_matches([',', '.', ';', ':'])
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_uppercase())
    }) {
        return Vec::new();
    }

    let (mut targets, mut cur) = (Vec::new(), Vec::new());
    for raw_tok in iter {
        let clean = raw_tok.trim_matches([',', '.', ';', ':']);
        let low = clean.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "in" | "for" | "to" | "on" | "because" | "anywhere" | "when" | "if"
        ) {
            break;
        }
        if matches!(low.as_str(), "or" | "and" | "/") {
            if !cur.is_empty() {
                targets.push(std::mem::take(&mut cur).join(" "));
            }
            continue;
        }
        if clean.chars().next().is_some_and(|c| c.is_ascii_uppercase())
            && clean.len() >= 2
            && !CAPITALIZED_STOP_WORDS.contains(&low.as_str())
        {
            cur.push(clean.to_string());
            if raw_tok.ends_with(',') {
                targets.push(std::mem::take(&mut cur).join(" "));
            }
        } else if !cur.is_empty() {
            targets.push(std::mem::take(&mut cur).join(" "));
        }
    }
    if !cur.is_empty() {
        targets.push(cur.join(" "));
    }
    targets
}

fn extract_numeric_constraint(clause: &str) -> Option<(f64, String, bool)> {
    let low = clause.to_ascii_lowercase();
    let (marker, is_floor) = [
        ("below $", 6usize, true),
        ("under $", 6, true),
        ("less than $", 10, true),
        ("sub-$", 4, true),
        ("minimum $", 8, true),
        ("at least $", 9, true),
        ("above $", 6, false),
        ("over $", 5, false),
    ]
    .into_iter()
    .find_map(|(pat, adv, fl)| low.find(pat).map(|pos| (pos + adv, fl)))?;

    let sub = clause.get(marker..)?;
    let tok = sub
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ')' | ';' | '+'))
        .next()?;
    let val = parse_amount_token(tok)?;
    let tail_low = sub.to_ascii_lowercase();
    let unit = if ["/yr", "annual", "per year"]
        .iter()
        .any(|p| tail_low.contains(p))
    {
        "usd/yr"
    } else if ["/mo", "per month"].iter().any(|p| tail_low.contains(p)) {
        "usd/mo"
    } else {
        "usd"
    };
    Some((val, unit.to_string(), is_floor))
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
}

fn extract_subject_terms(clause: &str) -> Vec<String> {
    // hardcode-scan: protocol — generic pricing/numeric anchor words extracted only when present in rule clause
    const NUMERIC_SUBJECT_ANCHORS: &[&str] = &[
        "price",
        "pricing",
        "contract",
        "pilot",
        "acv",
        "quote",
        "license",
        "enterprise",
        "tier",
        "rate",
    ];
    let low = clause.to_ascii_lowercase();
    let mut terms: Vec<String> = NUMERIC_SUBJECT_ANCHORS
        .iter()
        .filter(|&&w| low.contains(w))
        .map(|&w| w.to_string())
        .collect();
    if terms.is_empty() {
        terms.push("price".into());
    }
    terms
}

fn detect_vestige_tool_in_slice(slice_lower: &str) -> Option<&'static str> {
    KNOWN_VESTIGE_ORDER_TOOLS
        .iter()
        .find_map(|&(needle, canonical)| {
            contains_word_phrase(slice_lower, needle).then_some(canonical)
        })
}

fn contains_word_phrase(hay_lower: &str, phrase: &str) -> bool {
    hay_lower.match_indices(phrase).any(|(abs, _)| {
        let is_word = |c: char| c.is_alphanumeric() || c == '_';
        !hay_lower
            .get(..abs)
            .and_then(|s| s.chars().next_back())
            .is_some_and(is_word)
            && !hay_lower
                .get(abs + phrase.len()..)
                .and_then(|s| s.chars().next())
                .is_some_and(is_word)
    })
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
                "deploy" | "publish" => push_unique_lower(&mut gated_shell_verbs, &t),
                _ => push_unique_lower(&mut gated_tools, &t),
            }
        }
    }
    (gated_tools, gated_shell_verbs)
}

fn parse_natural_tool_order_targets(slice_lower: &str) -> (Vec<String>, Vec<String>) {
    // hardcode-scan: protocol — canonical tool family and shell verb mappings for ToolOrder rules
    const TARGET_GROUPS: &[(&[&str], &[&str], &[&str])] = &[
        (
            &["explore", "exploring", "exploration", "search", "searching"],
            &["grep", "glob"],
            &["rg", "grep", "select-string", "findstr", "fd", "find"],
        ),
        (
            &["grep", "grep_search", "ripgrep", "grepping"],
            &["grep"],
            &["rg", "grep", "select-string", "findstr"],
        ),
        (&["glob", "find_by_name"], &["glob"], &[]),
        (
            &["read", "read_file", "reading", "view_file"],
            &["read"],
            &[],
        ),
        (
            &[
                "edit",
                "editing",
                "edit_file",
                "modify",
                "modifying",
                "write",
                "writing",
                "write_file",
            ],
            &["edit", "write"],
            &[],
        ),
        (&["deploy", "deploying"], &[], &["deploy"]),
        (
            &["publish", "publishing"],
            &[],
            &["publish", "npm publish", "cargo publish"],
        ),
        (&["git push"], &[], &["git push"]),
        (&["git commit"], &[], &["git commit"]),
        (&["select-string", "select_string"], &[], &["select-string"]),
    ];
    let (mut tools, mut verbs) = (Vec::new(), Vec::new());
    for &(cues, t_list, v_list) in TARGET_GROUPS {
        if cues.iter().any(|c| contains_word_phrase(slice_lower, c)) {
            for t in t_list {
                push_unique_lower(&mut tools, t);
            }
            for v in v_list {
                push_unique_lower(&mut verbs, v);
            }
        }
    }
    (tools, verbs)
}

fn extract_natural_tool_order_rule(
    ctx: RuleCtx<'_>,
    low: &str,
    has_prohibition: bool,
    out: &mut Vec<CompiledRule>,
) -> bool {
    if !has_prohibition
        && !["always ", "must ", "call ", "run "]
            .iter()
            .any(|k| low.contains(k))
    {
        return false;
    }
    let req_and_targets = if let Some((left, right)) = low.split_once(" before ") {
        if !has_prohibition && let Some(req) = detect_vestige_tool_in_slice(left) {
            Some((req, right))
        } else {
            detect_vestige_tool_in_slice(right).map(|req| (req, left))
        }
    } else {
        [" without ", " until ", " unless "]
            .into_iter()
            .find_map(|sep| {
                low.split_once(sep)
                    .and_then(|(l, r)| detect_vestige_tool_in_slice(r).map(|req| (req, l)))
            })
    };
    let Some((required_tool, target_slice)) = req_and_targets else {
        return false;
    };
    let (gated_tools, gated_shell_verbs) = parse_natural_tool_order_targets(target_slice);
    if gated_tools.is_empty() && gated_shell_verbs.is_empty() {
        return false;
    }
    ctx.push(
        out,
        RuleSurface::ToolOrder,
        format!("Always call `{required_tool}` before gated operations"),
        CompiledPredicate::RequireToolBefore {
            required_tool: required_tool.to_string(),
            gated_tools,
            gated_shell_verbs,
        },
    );
    true
}

fn extract_natural_forbid_tool_rule(
    ctx: RuleCtx<'_>,
    clause: &str,
    low: &str,
    out: &mut Vec<CompiledRule>,
) -> bool {
    // hardcode-scan: closed-class — direct prohibition verb phrases for tool bans
    const FORBID_LEADS: &[&str] = &[
        "never use ",
        "do not use ",
        "don't use ",
        "never call ",
        "do not call ",
        "don't call ",
        "never ",
        "do not ",
        "don't ",
        "must never ",
        "must not ",
        "forbid ",
        "ban ",
    ];
    if !extract_quoted_spans_with_offsets(clause).is_empty()
        || clause.split_whitespace().any(|tok| {
            let c = tok.trim_matches(['"', '\'', '`', ',', ';']);
            (c.contains(['/', '\\']) || c.starts_with('.'))
                && c.len() >= 3
                && !c.starts_with("http")
        })
    {
        return false;
    }
    let Some(tail) = FORBID_LEADS.iter().find_map(|lead| {
        low.find(lead)
            .and_then(|pos| low.get(pos + lead.len()..))
            .map(str::trim)
            .filter(|t| !t.is_empty())
    }) else {
        return false;
    };
    let head_clean = tail
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    if !matches!(
        head_clean,
        "grep"
            | "grep_search"
            | "ripgrep"
            | "rg"
            | "glob"
            | "find_by_name"
            | "search"
            | "explore"
            | "deploy"
            | "publish"
            | "read_file"
            | "edit_file"
            | "write_file"
    ) {
        return false;
    }
    let (tool_names, shell_verbs) = if head_clean == "rg" {
        (
            vec!["grep".into()],
            ["rg", "grep", "select-string", "findstr"]
                .into_iter()
                .map(String::from)
                .collect(),
        )
    } else {
        parse_natural_tool_order_targets(head_clean)
    };
    if tool_names.is_empty() && shell_verbs.is_empty() {
        return false;
    }
    ctx.push(
        out,
        RuleSurface::ToolOrder,
        format!("Never invoke `{head_clean}`"),
        CompiledPredicate::ForbidToolUse {
            tool_names,
            shell_verbs,
        },
    );
    true
}
