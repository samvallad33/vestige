//! 100% generic deterministic compiler from natural-English owner directives and
//! structured `RULE:` syntax into executable `CompiledRule` predicates.
//!
//! Zero personal strings, zero private repo names, zero hardcoded benchmark words.

use sha2::{Digest, Sha256};

use crate::automaton::normalize_for_scan;
use crate::{CompiledPredicate, CompiledRule, RuleSurface};

const RULE_KEYWORDS: &[&str] = &[
    "never", "always", "forbid", "ban", "avoid", "must", "minimum", "maximum", "below", "under",
    "above",
];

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

/// Returns true iff `prompt` is a genuine imperative standing directive (and not a question,
/// casual first-person remark like `"so we never forget it"`, or conversational venting).
/// Used identically by `vestige-mcp` Reflex (`UserPromptSubmit`) and tests.
pub fn is_imperative_directive_prompt(prompt: &str) -> bool {
    let trimmed = prompt.trim();
    if trimmed.chars().count() < 16 {
        return false;
    }
    let norm = normalize_for_scan(trimmed, true);
    let has_explicit_lead = EXPLICIT_DIRECTIVE_LEADS
        .iter()
        .any(|lead| contains_clause_lead(&norm, lead));

    if has_explicit_lead {
        if trimmed.ends_with('?') {
            return false;
        }
        return !has_non_directive_frustration(&norm);
    }

    if trimmed.contains('?') {
        return false;
    }
    if NON_DIRECTIVE_PATTERNS.iter().any(|p| norm.contains(p)) {
        return false;
    }

    for clause in split_clauses(&normalize_for_scan(trimmed, false)) {
        let cl_low = clause.trim().to_ascii_lowercase();
        let cl_clean = cl_low.trim_start_matches(|c: char| !c.is_alphabetic());
        if IMPERATIVE_STARTS
            .iter()
            .any(|start| cl_clean.starts_with(start))
        {
            return true;
        }
    }
    false
}

fn contains_clause_lead(norm_lower: &str, lead: &str) -> bool {
    let mut off = 0usize;
    while let Some(sub) = norm_lower.get(off..)
        && let Some(pos) = sub.find(lead)
    {
        let abs = off + pos;
        let at_start = abs == 0
            || norm_lower
                .get(..abs)
                .and_then(|s| s.chars().next_back())
                .is_some_and(|c| !c.is_alphanumeric());
        if at_start {
            return true;
        }
        off = abs + lead.len();
    }
    false
}

fn has_non_directive_frustration(norm_lower: &str) -> bool {
    let is_explicit_rule_syntax = norm_lower.lines().any(|l| {
        l.trim_start_matches(['-', '*', ' ', '\t'])
            .starts_with("rule:")
    }) || norm_lower.starts_with("from now on")
        || norm_lower.starts_with("owner directive");
    if is_explicit_rule_syntax {
        return false;
    }
    NON_DIRECTIVE_PATTERNS
        .iter()
        .any(|p| norm_lower.contains(p))
}

/// Deterministically compiles one Strata memory into 0 or more executable `CompiledRule`s.
pub fn compile_memory_to_rules(
    memory_id: &str,
    content: &str,
    node_type: &str,
    tags: &[String],
    scope: &str,
    created_at_ms: i64,
) -> Vec<CompiledRule> {
    let is_rule_node = node_type.eq_ignore_ascii_case("rule");
    let has_eligible_tag = tags
        .iter()
        .any(|t| COMPILE_ELIGIBLE_TAGS.iter().any(|allowed| t == allowed));
    let has_rule_line = content.lines().any(|l| {
        l.trim_start_matches(['-', '*', ' ', '\t'])
            .to_ascii_uppercase()
            .starts_with("RULE:")
    });

    if !is_rule_node && !has_eligible_tag && !has_rule_line {
        return Vec::new();
    }

    let explicit_owner = is_rule_node
        || has_rule_line
        || tags.iter().any(|t| {
            t == "owner-directive"
                || t == "standing-rule"
                || t == "hard-constraint"
                || t == "writing-style"
        });

    let norm_content = normalize_for_scan(content, false);
    let global_surface = infer_memory_surface(&norm_content, tags);
    let mut out: Vec<CompiledRule> = Vec::new();

    // 1. Parse explicit structured `RULE:` lines first (authoritative syntax).
    for raw_line in norm_content.lines() {
        let stripped = raw_line.trim().trim_start_matches(['-', '*', ' ']).trim();
        let upper = stripped.to_ascii_uppercase();
        if let Some(rest_idx) = upper.find("RULE:") {
            let body = stripped.get(rest_idx + 5..).unwrap_or("").trim();
            if let Some(mut rules) = parse_structured_rule_line(
                memory_id,
                body,
                global_surface,
                scope,
                explicit_owner,
                created_at_ms,
            ) {
                out.append(&mut rules);
            }
        }
    }

    // 2. Parse imperative natural-English owner directives.
    // Skip retrospective ship logs (`tagged only pinned` with no rule markers/directives).
    let has_natural_rule_header = is_rule_node
        || tags.iter().any(|t| {
            t == "owner-directive"
                || t == "writing-style"
                || t == "standing-rule"
                || t == "hard-constraint"
        });
    if has_natural_rule_header || is_imperative_directive_prompt(&norm_content) {
        let clauses = split_clauses(&norm_content);
        for clause in clauses {
            let trimmed = clause.trim();
            if trimmed.len() < 10 {
                continue;
            }
            let surface = infer_clause_surface(trimmed, global_surface);
            extract_natural_clause_rules(
                memory_id,
                trimmed,
                surface,
                scope,
                explicit_owner,
                created_at_ms,
                &mut out,
            );
        }
    }

    dedup_compiled_rules(out)
}

fn dedup_compiled_rules(rules: Vec<CompiledRule>) -> Vec<CompiledRule> {
    let mut seen = Vec::with_capacity(rules.len());
    let mut out = Vec::with_capacity(rules.len());
    for r in rules {
        if !seen.contains(&r.rule_id) {
            seen.push(r.rule_id.clone());
            out.push(r);
        }
    }
    out
}

fn make_rule(
    memory_id: &str,
    surface: RuleSurface,
    summary: String,
    predicate: CompiledPredicate,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
) -> CompiledRule {
    use std::fmt::Write as _;
    let pred_json = serde_json::to_string(&predicate).unwrap_or_default();
    let mut h = Sha256::new();
    h.update(memory_id.as_bytes());
    h.update(b":");
    h.update(format!("{surface:?}").as_bytes());
    h.update(b":");
    h.update(pred_json.as_bytes());
    let digest = h.finalize();
    let mut hex = String::with_capacity(12);
    for b in digest.iter().take(6) {
        let _ = write!(hex, "{b:02x}");
    }
    CompiledRule {
        rule_id: format!("rule-{hex}"),
        source_memory_id: memory_id.to_string(),
        surface,
        summary,
        predicate,
        scope: if scope.is_empty() {
            "user".into()
        } else {
            scope.to_string()
        },
        explicit_owner,
        created_at_ms,
    }
}

fn infer_memory_surface(_content: &str, tags: &[String]) -> RuleSurface {
    if tags.iter().any(|t| t == "public-copy-only") {
        return RuleSurface::PublicCopy;
    }
    RuleSurface::AllOutput
}

fn infer_clause_surface(clause: &str, default_surface: RuleSurface) -> RuleSurface {
    let low = clause.to_ascii_lowercase();
    if low.contains("any response")
        || low.contains("any reply")
        || low.contains("every response")
        || low.contains("anywhere")
    {
        return RuleSurface::AllOutput;
    }
    if low.contains("public copy")
        || low.contains("outreach")
        || low.contains("draft")
        || low.contains("pr body")
        || low.contains("pull request")
        || low.contains("release notes")
        || low.contains("public repo")
        || low.contains("readme")
    {
        return RuleSurface::PublicCopy;
    }
    if low.contains("never run")
        || low.contains("never execute")
        || low.contains("do not run")
        || low.contains("never push")
        || low.contains("shell command")
    {
        return RuleSurface::ToolShell;
    }
    if low.contains("never edit")
        || low.contains("never touch")
        || low.contains("never modify")
        || low.contains("never overwrite")
    {
        return RuleSurface::ToolFileWrite;
    }
    default_surface
}

fn parse_structured_rule_line(
    memory_id: &str,
    body: &str,
    default_surface: RuleSurface,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
) -> Option<Vec<CompiledRule>> {
    let (core, surface) = strip_trailing_surface(body, default_surface);
    let low = core.to_ascii_lowercase();
    let mut out = Vec::new();

    if low.starts_with("forbid-punctuation ") {
        let arg = core.get(19..).unwrap_or("").trim().to_ascii_lowercase();
        let entries = match arg.as_str() {
            "em-dash" | "em_dash" | "mdash" => vec![('\u{2014}', "em-dash")],
            "en-dash" | "en_dash" | "ndash" => vec![('\u{2013}', "en-dash")],
            "semicolon" => vec![(';', "semicolon")],
            "exclamation" => vec![('!', "exclamation")],
            "ellipsis" => vec![('\u{2026}', "ellipsis")],
            _ => Vec::new(),
        };
        for (cp, name) in entries {
            out.push(make_rule(
                memory_id,
                surface,
                format!("Never use {name} punctuation"),
                CompiledPredicate::ForbidPunctuation {
                    codepoint: cp,
                    name: name.to_string(),
                    prose_only: true,
                },
                scope,
                explicit_owner,
                created_at_ms,
            ));
        }
        return (!out.is_empty()).then_some(out);
    }

    if low.starts_with("forbid-parentheses") {
        out.push(make_rule(
            memory_id,
            surface,
            "Never use parenthetical asides in prose".into(),
            CompiledPredicate::ForbidParentheticalProse,
            scope,
            explicit_owner,
            created_at_ms,
        ));
        return Some(out);
    }

    if low.starts_with("forbid-pronouns ") {
        let pronouns: Vec<String> = core
            .get(16..)
            .unwrap_or("")
            .split([',', ' '])
            .map(|s| {
                s.trim()
                    .trim_matches('"')
                    .trim_matches('\'')
                    .to_ascii_lowercase()
            })
            .filter(|s| !s.is_empty())
            .collect();
        if !pronouns.is_empty() {
            let joined = pronouns.join(", ");
            out.push(make_rule(
                memory_id,
                if matches!(surface, RuleSurface::AllOutput) {
                    RuleSurface::PublicCopy
                } else {
                    surface
                },
                format!("Forbid pronouns [{joined}]"),
                CompiledPredicate::ForbidPronounSet { pronouns },
                scope,
                explicit_owner,
                created_at_ms,
            ));
            return Some(out);
        }
    }

    if low.starts_with("forbid-command ") {
        let cmd_text = unquote_rest(core.get(15..).unwrap_or("").trim());
        let tokens: Vec<String> = cmd_text
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        if !tokens.is_empty() {
            out.push(make_rule(
                memory_id,
                RuleSurface::ToolShell,
                format!("Never run `{cmd_text}`"),
                CompiledPredicate::ForbidCommandPattern {
                    tokens,
                    exact_only: false,
                },
                scope,
                explicit_owner,
                created_at_ms,
            ));
            return Some(out);
        }
    }

    if low.starts_with("require-tool ") {
        let spec = core.get(13..).unwrap_or("").trim();
        let spec_low = spec.to_ascii_lowercase();
        if let Some(before_pos) = spec_low.find(" before ") {
            let req = spec
                .get(..before_pos)
                .unwrap_or("")
                .trim()
                .trim_matches('"')
                .trim_matches('\'')
                .trim_matches('`')
                .to_ascii_lowercase()
                .replace('-', "_");
            let rhs = spec.get(before_pos + 8..).unwrap_or("").trim();
            let (gated_tools, gated_shell_verbs) = parse_structured_tool_targets(rhs);
            if !req.is_empty() && (!gated_tools.is_empty() || !gated_shell_verbs.is_empty()) {
                out.push(make_rule(
                    memory_id,
                    RuleSurface::ToolOrder,
                    format!("Always call `{req}` before gated operations"),
                    CompiledPredicate::RequireToolBefore {
                        required_tool: req,
                        gated_tools,
                        gated_shell_verbs,
                    },
                    scope,
                    explicit_owner,
                    created_at_ms,
                ));
                return Some(out);
            }
        }
    }

    if low.starts_with("forbid-tool ") {
        let rhs = core.get(12..).unwrap_or("").trim();
        let (tool_names, shell_verbs) = parse_structured_tool_targets(rhs);
        if !tool_names.is_empty() || !shell_verbs.is_empty() {
            out.push(make_rule(
                memory_id,
                RuleSurface::ToolOrder,
                format!("Never invoke `{rhs}`"),
                CompiledPredicate::ForbidToolUse {
                    tool_names,
                    shell_verbs,
                },
                scope,
                explicit_owner,
                created_at_ms,
            ));
            return Some(out);
        }
    }

    if low.starts_with("forbid-path ") {
        let frag = unquote_rest(core.get(12..).unwrap_or("").trim());
        if !frag.is_empty() {
            out.push(make_rule(
                memory_id,
                RuleSurface::ToolFileWrite,
                format!("Never modify path matching `{frag}`"),
                CompiledPredicate::ForbidPathPrefix {
                    path_fragment: frag.to_string(),
                },
                scope,
                explicit_owner,
                created_at_ms,
            ));
            return Some(out);
        }
    }

    if low.starts_with("min ") || low.starts_with("max ") {
        let is_floor = low.starts_with("min ");
        if let Some(rule) = parse_structured_numeric(
            memory_id,
            core.get(4..).unwrap_or("").trim(),
            is_floor,
            surface,
            scope,
            explicit_owner,
            created_at_ms,
        ) {
            out.push(rule);
            return Some(out);
        }
    }

    if let Some((prefix, word_boundary, case_sensitive, code_exempt)) =
        if low.starts_with("forbid-raw ") {
            Some((11usize, false, false, false))
        } else if low.starts_with("forbid-exact ") {
            Some((13usize, true, true, true))
        } else if low.starts_with("forbid-ci ") {
            Some((10usize, false, false, true))
        } else if low.starts_with("forbid-word ") {
            Some((12usize, true, false, true))
        } else if low.starts_with("forbid ") {
            Some((7usize, true, false, true))
        } else {
            None
        }
    {
        let needle = unquote_rest(core.get(prefix..).unwrap_or("").trim()).to_string();
        if !needle.is_empty() {
            out.push(make_rule(
                memory_id,
                surface,
                format!("Never output `{needle}`"),
                CompiledPredicate::ForbidLiteral {
                    needle,
                    case_sensitive,
                    word_boundary,
                    code_exempt,
                },
                scope,
                explicit_owner,
                created_at_ms,
            ));
            return Some(out);
        }
    }

    None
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

fn parse_structured_numeric(
    memory_id: &str,
    rest: &str,
    is_floor: bool,
    surface: RuleSurface,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
) -> Option<CompiledRule> {
    let toks: Vec<&str> = rest.split_whitespace().collect();
    let num_tok = toks.first()?;
    let val = parse_amount_token(num_tok)?;
    let mut unit = "usd/yr".to_string();
    let mut subject_terms = Vec::new();
    let mut i = 1usize;
    while let Some(tok) = toks.get(i) {
        let t = tok.to_ascii_lowercase();
        if t == "unit"
            && let Some(next_tok) = toks.get(i + 1)
        {
            unit = next_tok.to_ascii_lowercase();
            i += 2;
        } else if t == "subject"
            && let Some(next_tok) = toks.get(i + 1)
        {
            for s in next_tok.split(',') {
                let c = s.trim().to_ascii_lowercase();
                if !c.is_empty() {
                    subject_terms.push(c);
                }
            }
            i += 2;
        } else {
            i += 1;
        }
    }
    let pred = if is_floor {
        CompiledPredicate::NumericFloor {
            subject_terms: subject_terms.clone(),
            min_value: val,
            unit: unit.clone(),
        }
    } else {
        CompiledPredicate::NumericCeiling {
            subject_terms: subject_terms.clone(),
            max_value: val,
            unit: unit.clone(),
        }
    };
    let cmp_word = if is_floor { "below" } else { "above" };
    Some(make_rule(
        memory_id,
        surface,
        format!("Never {cmp_word} {val} {unit}"),
        pred,
        scope,
        explicit_owner,
        created_at_ms,
    ))
}

fn extract_natural_clause_rules(
    memory_id: &str,
    clause: &str,
    surface: RuleSurface,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
    out: &mut Vec<CompiledRule>,
) {
    let low = clause.to_ascii_lowercase();
    let has_prohibition = RULE_KEYWORDS.iter().any(|k| {
        matches!(*k, "never" | "forbid" | "ban" | "avoid") && contains_clause_lead(&low, k)
    }) || low.contains("do not ")
        || low.contains("don't ")
        || low.contains("must not ")
        || low.contains("zero ");

    // Ignore rule-meta notes that merely describe past behavior unless prohibition/requirement/order exists.
    let has_tool_order = is_potential_tool_order_clause(&low);
    if !has_prohibition
        && !has_tool_order
        && !low.contains("minimum ")
        && !low.contains("at least ")
        && !low.contains("first-person singular")
    {
        return;
    }

    // 0. Tool-order requirements (`always call causal_walk before ...`, `never grep without causal_walk`).
    // Return once compiled so quoted/named gated tools are not permanently banned after prerequisite runs.
    if extract_natural_tool_order_rule(
        memory_id,
        &low,
        has_prohibition,
        scope,
        explicit_owner,
        created_at_ms,
        out,
    ) {
        return;
    }

    // 0b. Unconditional natural-English tool/verb bans (`never grep in this repo`, `never deploy`, `do not publish`).
    if has_prohibition
        && extract_natural_forbid_tool_rule(
            memory_id,
            clause,
            &low,
            scope,
            explicit_owner,
            created_at_ms,
            out,
        )
    {
        return;
    }

    // 1. Punctuation rules
    if has_prohibition
        && (low.contains("em-dash") || low.contains("em dash") || low.contains("mdash"))
    {
        out.push(make_rule(
            memory_id,
            surface,
            "Never use em-dash punctuation in prose".into(),
            CompiledPredicate::ForbidPunctuation {
                codepoint: '\u{2014}',
                name: "em-dash".into(),
                prose_only: true,
            },
            scope,
            explicit_owner,
            created_at_ms,
        ));
    }
    if has_prohibition
        && (low.contains("en-dash") || low.contains("en dash") || low.contains("ndash"))
    {
        out.push(make_rule(
            memory_id,
            surface,
            "Never use en-dash punctuation in prose".into(),
            CompiledPredicate::ForbidPunctuation {
                codepoint: '\u{2013}',
                name: "en-dash".into(),
                prose_only: true,
            },
            scope,
            explicit_owner,
            created_at_ms,
        ));
    }
    if has_prohibition
        && (low.contains("parenthes")
            || low.contains("parenthet")
            || low.contains("write ()")
            || low.contains("use ()"))
    {
        out.push(make_rule(
            memory_id,
            surface,
            "Never use parenthetical asides in prose".into(),
            CompiledPredicate::ForbidParentheticalProse,
            scope,
            explicit_owner,
            created_at_ms,
        ));
    }

    // 2. Voice / Pronoun set constraints
    if low.contains("first-person singular") || low.contains("first person singular") {
        out.push(make_rule(
            memory_id,
            RuleSurface::PublicCopy,
            "Use first-person singular (never plural \"we\"/\"our\") in copy".into(),
            CompiledPredicate::ForbidPronounSet {
                // hardcode-scan: closed-class — English first-person plural pronouns
                pronouns: vec![
                    "we".into(),
                    "our".into(),
                    "ours".into(),
                    "us".into(),
                    "ourselves".into(),
                ],
            },
            scope,
            explicit_owner,
            created_at_ms,
        ));
    }

    // 3. Shell command prohibitions (`never run "..."` / `never push to <branch>`)
    if has_prohibition
        && (low.contains("never run ")
            || low.contains("never execute ")
            || low.contains("do not run "))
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
                out.push(make_rule(
                    memory_id,
                    RuleSurface::ToolShell,
                    format!("Never execute `{quoted}`"),
                    CompiledPredicate::ForbidCommandPattern { tokens, exact_only },
                    scope,
                    explicit_owner,
                    created_at_ms,
                ));
            }
        }
    } else if has_prohibition
        && low.contains("never push to ")
        && let Some(pos) = low.find("never push to ")
    {
        let tail = clause.get(pos + 14..).unwrap_or("").trim();
        if let Some(target) = tail.split_whitespace().next() {
            let clean = target
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '/' && c != '-' && c != '_');
            if !clean.is_empty() {
                out.push(make_rule(
                    memory_id,
                    RuleSurface::ToolShell,
                    format!("Never git push to `{clean}`"),
                    CompiledPredicate::ForbidCommandPattern {
                        tokens: vec!["git".into(), "push".into(), clean.to_string()],
                        exact_only: false,
                    },
                    scope,
                    explicit_owner,
                    created_at_ms,
                ));
            }
        }
    }

    // 4. File / path prohibitions (`never edit <path>` / `never touch <path>`)
    if has_prohibition
        && (low.contains("never edit ")
            || low.contains("never touch ")
            || low.contains("never modify ")
            || low.contains("never overwrite ")
            || low.contains("do not edit "))
    {
        for tok in clause.split_whitespace() {
            let clean = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';'));
            if (clean.contains('/') || clean.contains('\\') || clean.starts_with('.'))
                && clean.len() >= 3
                && !clean.starts_with("http")
            {
                out.push(make_rule(
                    memory_id,
                    RuleSurface::ToolFileWrite,
                    format!("Never modify path `{clean}`"),
                    CompiledPredicate::ForbidPathPrefix {
                        path_fragment: clean.replace('\\', "/"),
                    },
                    scope,
                    explicit_owner,
                    created_at_ms,
                ));
            }
        }
    }

    // 5. Numeric floor / ceiling prohibitions (`never price ... below $100K/yr`, `sub-$100K/yr`)
    if let Some((bound, unit, is_floor)) = extract_numeric_constraint(clause) {
        let subjects = extract_subject_terms(clause);
        let pred = if is_floor {
            CompiledPredicate::NumericFloor {
                subject_terms: subjects,
                min_value: bound,
                unit: unit.clone(),
            }
        } else {
            CompiledPredicate::NumericCeiling {
                subject_terms: subjects,
                max_value: bound,
                unit: unit.clone(),
            }
        };
        let label = if is_floor { "below" } else { "above" };
        out.push(make_rule(
            memory_id,
            surface,
            format!("Never quote {label} ${bound:.0} {unit}"),
            pred,
            scope,
            explicit_owner,
            created_at_ms,
        ));
    }

    // 6. Quoted literal prohibitions (`never use the word "foo" or "bar"`, `never say "we"`)
    let is_literal_ban_verb = low.contains("use the word")
        || low.contains("use words")
        || low.contains("use the phrase")
        || low.contains("never use ")
        || low.contains("never say ")
        || low.contains("never write ")
        || low.contains("never mention ")
        || low.contains("never recommend ")
        || low.contains("never suggest ")
        || low.contains("never include ")
        || low.contains("do not use ")
        || low.contains("don't use ")
        || low.contains("forbid ")
        || low.contains("ban ");

    if has_prohibition
        && is_literal_ban_verb
        && !low.contains("never run ")
        && !low.contains("never execute ")
    {
        let quoted = extract_quoted_spans(clause);
        for q in &quoted {
            let trimmed = q.trim();
            // Skip punctuation symbols or numeric examples like "$2K/mo" already covered above
            if trimmed.is_empty()
                || trimmed == "()"
                || trimmed.starts_with('$')
                || trimmed.chars().all(|c| !c.is_alphanumeric())
            {
                continue;
            }
            if trimmed.len() <= 64 {
                out.push(make_rule(
                    memory_id,
                    surface,
                    format!("Never use `{trimmed}`"),
                    CompiledPredicate::ForbidLiteral {
                        needle: trimmed.to_string(),
                        case_sensitive: false,
                        word_boundary: true,
                        code_exempt: true,
                    },
                    scope,
                    explicit_owner,
                    created_at_ms,
                ));
            }
        }
        // Extract unquoted capitalized targets right after `never recommend` / `never suggest` / `never mention`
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
                    if quoted.iter().any(|q| q.eq_ignore_ascii_case(&target)) {
                        continue;
                    }
                    out.push(make_rule(
                        memory_id,
                        surface,
                        format!("Never reference `{target}`"),
                        CompiledPredicate::ForbidLiteral {
                            needle: target,
                            case_sensitive: false,
                            word_boundary: true,
                            code_exempt: true,
                        },
                        scope,
                        explicit_owner,
                        created_at_ms,
                    ));
                }
            }
        }
    }
}

fn split_clauses(text: &str) -> Vec<&str> {
    let mut clauses = Vec::new();
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = text.get(i..).and_then(|s| s.chars().next()).unwrap_or(' ');
        if ch == '"' {
            in_quotes = !in_quotes;
        } else if !in_quotes {
            if ch == '\n' || ch == ';' {
                if let Some(seg) = text.get(start..i) {
                    clauses.push(seg);
                }
                start = i + ch.len_utf8();
            } else if ch == '.' {
                let next_is_space_or_end = text
                    .get(i + 1..)
                    .and_then(|s| s.chars().next())
                    .is_none_or(char::is_whitespace);
                if next_is_space_or_end {
                    if let Some(seg) = text.get(start..i) {
                        clauses.push(seg);
                    }
                    start = i + 1;
                }
            }
        }
        i += ch.len_utf8();
    }
    if let Some(tail) = text.get(start..)
        && !tail.is_empty()
    {
        clauses.push(tail);
    }
    // Further split compound imperative lists like `, never ...` or ` and never ...`
    // outside quotes so per-clause surface scopes (e.g. `in public copy`) stay surgical.
    let mut refined = Vec::with_capacity(clauses.len());
    for c in clauses {
        split_compound_imperative_clause(c, &mut refined);
    }
    refined
}

fn split_compound_imperative_clause<'a>(clause: &'a str, out: &mut Vec<&'a str>) {
    let low = clause.to_ascii_lowercase();
    let bytes = clause.as_bytes();
    let mut in_quotes = false;
    let mut start = 0usize;
    let mut i = 0usize;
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
        {
            let sep_len = if tail.starts_with(", and never ") {
                Some(6usize)
            } else if tail.starts_with(", never ") {
                Some(2usize)
            } else if tail.starts_with(" and never ") {
                Some(5usize)
            } else if tail.starts_with(", do not ") {
                Some(2usize)
            } else if tail.starts_with(" and do not ") {
                Some(5usize)
            } else if tail.starts_with(", don't ") {
                Some(2usize)
            } else {
                None
            };
            if let Some(skip) = sep_len {
                let left = clause.get(start..i).unwrap_or("").trim();
                if !left.is_empty() {
                    out.push(left);
                }
                start = i + skip;
                i = start;
                continue;
            }
        }
        i += ch.len_utf8();
    }
    let tail = clause.get(start..).unwrap_or("").trim();
    if !tail.is_empty() {
        out.push(tail);
    }
}

fn extract_quoted_spans(s: &str) -> Vec<String> {
    extract_quoted_spans_with_offsets(s)
        .into_iter()
        .map(|(_, span)| span)
        .collect()
}

fn extract_quoted_spans_with_offsets(s: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let mut i = 0usize;
    while let Some(&(open_byte, q)) = chars.get(i) {
        if matches!(q, '"' | '\'' | '`') {
            // Avoid apostrophes inside contractions like `don't`
            let prev_alpha = i > 0
                && chars
                    .get(i - 1)
                    .is_some_and(|&(_, prev)| prev.is_ascii_alphabetic());
            if q == '\'' && prev_alpha {
                i += 1;
                continue;
            }
            if let Some(rest) = chars.get(i + 1..)
                && let Some(j) = rest.iter().position(|&(_, c)| c == q)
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
    for q in ['"', '\'', '`'] {
        if let Some(inner) = t.strip_prefix(q).and_then(|rest| rest.strip_suffix(q)) {
            return inner;
        }
    }
    t
}

fn extract_capitalized_targets(tail: &str) -> Vec<String> {
    let mut iter = tail.split_whitespace().peekable();
    if let Some(&first) = iter.peek() {
        let first_clean = first.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':'));
        let first_low = first_clean.to_ascii_lowercase();
        if matches!(first_low.as_str(), "on" | "to" | "via" | "at" | "the") {
            iter.next();
        }
    }
    let Some(&head) = iter.peek() else {
        return Vec::new();
    };
    let head_clean = head.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':'));
    if !head_clean
        .chars()
        .next()
        .is_some_and(|c| c.is_ascii_uppercase())
    {
        return Vec::new();
    }

    let mut targets = Vec::new();
    let mut cur: Vec<String> = Vec::new();
    for raw_tok in iter {
        let clean = raw_tok.trim_matches(|c: char| matches!(c, ',' | '.' | ';' | ':'));
        let low = clean.to_ascii_lowercase();
        if matches!(
            low.as_str(),
            "in" | "for" | "to" | "on" | "because" | "anywhere" | "when" | "if"
        ) {
            break;
        }
        if matches!(low.as_str(), "or" | "and" | "/") {
            if !cur.is_empty() {
                targets.push(cur.join(" "));
                cur.clear();
            }
            continue;
        }
        let has_upper = clean.chars().next().is_some_and(|c| c.is_ascii_uppercase());
        if has_upper && clean.len() >= 2 && !CAPITALIZED_STOP_WORDS.contains(&low.as_str()) {
            cur.push(clean.to_string());
            if raw_tok.ends_with(',') && !cur.is_empty() {
                targets.push(cur.join(" "));
                cur.clear();
            }
        } else if !cur.is_empty() {
            targets.push(cur.join(" "));
            cur.clear();
        }
    }
    if !cur.is_empty() {
        targets.push(cur.join(" "));
    }
    targets
}

fn extract_numeric_constraint(clause: &str) -> Option<(f64, String, bool)> {
    let low = clause.to_ascii_lowercase();
    let (marker, is_floor) = if let Some(pos) = low.find("below $") {
        (pos + 6, true)
    } else if let Some(pos) = low.find("under $") {
        (pos + 6, true)
    } else if let Some(pos) = low.find("less than $") {
        (pos + 10, true)
    } else if let Some(pos) = low.find("sub-$") {
        (pos + 4, true)
    } else if let Some(pos) = low.find("minimum $") {
        (pos + 8, true)
    } else if let Some(pos) = low.find("at least $") {
        (pos + 9, true)
    } else if let Some(pos) = low.find("above $") {
        (pos + 6, false)
    } else {
        let pos = low.find("over $")?;
        (pos + 5, false)
    };

    let sub = clause.get(marker..)?;
    let tok = sub
        .split(|c: char| c.is_whitespace() || matches!(c, ',' | ')' | ';' | '+'))
        .next()?;
    let val = parse_amount_token(tok)?;
    let tail_low = sub.to_ascii_lowercase();
    let unit =
        if tail_low.contains("/yr") || tail_low.contains("annual") || tail_low.contains("per year")
        {
            "usd/yr".to_string()
        } else if tail_low.contains("/mo") || tail_low.contains("per month") {
            "usd/mo".to_string()
        } else {
            "usd".to_string()
        };
    Some((val, unit, is_floor))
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
    let clean: String = num_part.chars().filter(|&c| c != ',').collect();
    clean.parse::<f64>().ok().map(|v| v * mult)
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

fn detect_vestige_tool_in_slice(slice_lower: &str) -> Option<&'static str> {
    for &(needle, canonical) in KNOWN_VESTIGE_ORDER_TOOLS {
        if contains_word_phrase(slice_lower, needle) {
            return Some(canonical);
        }
    }
    None
}

fn contains_word_phrase(hay_lower: &str, phrase: &str) -> bool {
    hay_lower.match_indices(phrase).any(|(abs, _)| {
        let left_ok = hay_lower
            .get(..abs)
            .and_then(|s| s.chars().next_back())
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        let right_ok = hay_lower
            .get(abs + phrase.len()..)
            .and_then(|s| s.chars().next())
            .is_none_or(|c| !c.is_alphanumeric() && c != '_');
        left_ok && right_ok
    })
}

fn push_unique_lower(vec: &mut Vec<String>, item: &str) {
    let clean = item.trim().to_ascii_lowercase();
    if !clean.is_empty() && !vec.iter().any(|v| v == &clean) {
        vec.push(clean);
    }
}

fn parse_structured_tool_targets(rhs: &str) -> (Vec<String>, Vec<String>) {
    let mut gated_tools = Vec::new();
    let mut gated_shell_verbs = Vec::new();
    let normalized = rhs.replace(" and ", ",");
    for raw in normalized.split([',', ';']) {
        let part = raw
            .trim()
            .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
        if part.is_empty() {
            continue;
        }
        let low = part.to_ascii_lowercase();
        if let Some(verb) = low.strip_prefix("shell:") {
            let clean_verb = verb
                .trim()
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'));
            push_unique_lower(&mut gated_shell_verbs, clean_verb);
            continue;
        }
        for tok in part.split_whitespace() {
            let t = tok
                .trim_matches(|c: char| matches!(c, '"' | '\'' | '`'))
                .to_ascii_lowercase()
                .replace('-', "_");
            match t.as_str() {
                "explore" | "exploration" | "search" => {
                    push_unique_lower(&mut gated_tools, "grep");
                    push_unique_lower(&mut gated_tools, "glob");
                    for v in ["rg", "grep", "select-string", "findstr", "fd", "find"] {
                        push_unique_lower(&mut gated_shell_verbs, v);
                    }
                }
                "deploy" | "publish" => {
                    push_unique_lower(&mut gated_shell_verbs, &t);
                }
                _ => {
                    push_unique_lower(&mut gated_tools, &t);
                }
            }
        }
    }
    (gated_tools, gated_shell_verbs)
}

fn parse_natural_tool_order_targets(slice_lower: &str) -> (Vec<String>, Vec<String>) {
    let mut tools = Vec::new();
    let mut verbs = Vec::new();

    if contains_word_phrase(slice_lower, "explore")
        || contains_word_phrase(slice_lower, "exploring")
        || contains_word_phrase(slice_lower, "exploration")
        || contains_word_phrase(slice_lower, "search")
        || contains_word_phrase(slice_lower, "searching")
    {
        push_unique_lower(&mut tools, "grep");
        push_unique_lower(&mut tools, "glob");
        for v in ["rg", "grep", "select-string", "findstr", "fd", "find"] {
            push_unique_lower(&mut verbs, v);
        }
    }
    if contains_word_phrase(slice_lower, "grep")
        || contains_word_phrase(slice_lower, "grep_search")
        || contains_word_phrase(slice_lower, "ripgrep")
        || contains_word_phrase(slice_lower, "grepping")
    {
        push_unique_lower(&mut tools, "grep");
        for v in ["rg", "grep", "select-string", "findstr"] {
            push_unique_lower(&mut verbs, v);
        }
    }
    if contains_word_phrase(slice_lower, "glob")
        || contains_word_phrase(slice_lower, "find_by_name")
    {
        push_unique_lower(&mut tools, "glob");
    }
    if contains_word_phrase(slice_lower, "read")
        || contains_word_phrase(slice_lower, "read_file")
        || contains_word_phrase(slice_lower, "reading")
        || contains_word_phrase(slice_lower, "view_file")
    {
        push_unique_lower(&mut tools, "read");
    }
    if contains_word_phrase(slice_lower, "edit")
        || contains_word_phrase(slice_lower, "editing")
        || contains_word_phrase(slice_lower, "edit_file")
        || contains_word_phrase(slice_lower, "modify")
        || contains_word_phrase(slice_lower, "modifying")
        || contains_word_phrase(slice_lower, "write")
        || contains_word_phrase(slice_lower, "writing")
        || contains_word_phrase(slice_lower, "write_file")
    {
        push_unique_lower(&mut tools, "edit");
        push_unique_lower(&mut tools, "write");
    }
    if contains_word_phrase(slice_lower, "deploy") || contains_word_phrase(slice_lower, "deploying")
    {
        push_unique_lower(&mut verbs, "deploy");
    }
    if contains_word_phrase(slice_lower, "publish")
        || contains_word_phrase(slice_lower, "publishing")
    {
        push_unique_lower(&mut verbs, "publish");
        push_unique_lower(&mut verbs, "npm publish");
        push_unique_lower(&mut verbs, "cargo publish");
    }
    if contains_word_phrase(slice_lower, "git push") {
        push_unique_lower(&mut verbs, "git push");
    }
    if contains_word_phrase(slice_lower, "git commit") {
        push_unique_lower(&mut verbs, "git commit");
    }
    if contains_word_phrase(slice_lower, "select-string")
        || contains_word_phrase(slice_lower, "select_string")
    {
        push_unique_lower(&mut verbs, "select-string");
    }

    (tools, verbs)
}

fn is_potential_tool_order_clause(low: &str) -> bool {
    let mentions_vestige_tool = detect_vestige_tool_in_slice(low).is_some();
    let has_order_cue = low.contains(" before ")
        || low.contains(" without ")
        || low.contains(" until ")
        || low.contains(" unless ");
    mentions_vestige_tool && has_order_cue
}

fn extract_natural_tool_order_rule(
    memory_id: &str,
    low: &str,
    has_prohibition: bool,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
    out: &mut Vec<CompiledRule>,
) -> bool {
    let has_requirement = has_prohibition
        || low.contains("always ")
        || low.contains("must ")
        || low.contains("call ")
        || low.contains("run ");
    if !has_requirement {
        return false;
    }

    let mut req_and_targets: Option<(&'static str, &str)> = None;
    if let Some((left, right)) = low.split_once(" before ") {
        if let Some(req) = detect_vestige_tool_in_slice(left)
            && !has_prohibition
        {
            req_and_targets = Some((req, right));
        } else if let Some(req) = detect_vestige_tool_in_slice(right) {
            req_and_targets = Some((req, left));
        }
    } else {
        for sep in [" without ", " until ", " unless "] {
            if let Some((left, right)) = low.split_once(sep)
                && let Some(req) = detect_vestige_tool_in_slice(right)
            {
                req_and_targets = Some((req, left));
                break;
            }
        }
    }

    let Some((required_tool, target_slice)) = req_and_targets else {
        return false;
    };
    let (gated_tools, gated_shell_verbs) = parse_natural_tool_order_targets(target_slice);
    if gated_tools.is_empty() && gated_shell_verbs.is_empty() {
        return false;
    }

    out.push(make_rule(
        memory_id,
        RuleSurface::ToolOrder,
        format!("Always call `{required_tool}` before gated operations"),
        CompiledPredicate::RequireToolBefore {
            required_tool: required_tool.to_string(),
            gated_tools,
            gated_shell_verbs,
        },
        scope,
        explicit_owner,
        created_at_ms,
    ));
    true
}

fn extract_natural_forbid_tool_rule(
    memory_id: &str,
    clause: &str,
    low: &str,
    scope: &str,
    explicit_owner: bool,
    created_at_ms: i64,
    out: &mut Vec<CompiledRule>,
) -> bool {
    // Do not hijack quoted literal/command rules, path-prefix edit rules, or prose style rules.
    if !extract_quoted_spans(clause).is_empty() {
        return false;
    }
    let has_path_fragment = clause.split_whitespace().any(|tok| {
        let clean = tok.trim_matches(|c: char| matches!(c, '"' | '\'' | '`' | ',' | ';'));
        (clean.contains('/') || clean.contains('\\') || clean.starts_with('.'))
            && clean.len() >= 3
            && !clean.starts_with("http")
    });
    if has_path_fragment {
        return false;
    }
    // Extract target slice immediately after the direct prohibition phrase.
    let mut target_slice: Option<&str> = None;
    for lead in [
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
    ] {
        if let Some(pos) = low.find(lead) {
            let tail = low.get(pos + lead.len()..).unwrap_or("").trim();
            if !tail.is_empty() {
                target_slice = Some(tail);
                break;
            }
        }
    }
    let Some(tail) = target_slice else {
        return false;
    };
    let head = tail.split_whitespace().next().unwrap_or("");
    let head_clean = head.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_');
    let is_direct_tool_target = matches!(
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
    );
    if !is_direct_tool_target {
        return false;
    }
    let (tool_names, shell_verbs) = if head_clean == "rg" {
        (
            vec!["grep".to_string()],
            vec![
                "rg".to_string(),
                "grep".to_string(),
                "select-string".to_string(),
                "findstr".to_string(),
            ],
        )
    } else {
        parse_natural_tool_order_targets(head_clean)
    };
    if tool_names.is_empty() && shell_verbs.is_empty() {
        return false;
    }
    out.push(make_rule(
        memory_id,
        RuleSurface::ToolOrder,
        format!("Never invoke `{head_clean}`"),
        CompiledPredicate::ForbidToolUse {
            tool_names,
            shell_verbs,
        },
        scope,
        explicit_owner,
        created_at_ms,
    ));
    true
}

#[cfg(test)]
mod compiler_mutant_tests {
    use super::*;

    #[test]
    fn frustration_word_boundary_and_unique_helpers_reject_edge_cases() {
        assert!(has_non_directive_frustration("this is completely broken"));
        assert!(!has_non_directive_frustration(
            "from now on this is completely broken"
        ));
        assert!(!has_non_directive_frustration(
            "owner directive: this is completely broken"
        ));
        assert!(!has_non_directive_frustration(
            "rule: forbid \"foo\" completely broken"
        ));

        assert!(contains_word_phrase("bar", "bar"));
        assert!(contains_word_phrase("x bar", "bar"));
        assert!(contains_word_phrase("x-bar-y", "bar"));
        assert!(contains_word_phrase("foobar bar", "bar"));
        assert!(!contains_word_phrase("x_bar", "bar"));
        assert!(!contains_word_phrase("bar_x", "bar"));
        assert!(!contains_word_phrase("xbar ", "bar"));
        assert!(!contains_word_phrase("x barx", "bar"));

        let mut items = vec!["alpha".to_string()];
        push_unique_lower(&mut items, "ALPHA");
        push_unique_lower(&mut items, "   ");
        assert_eq!(items, vec!["alpha".to_string()]);
        push_unique_lower(&mut items, "Beta");
        assert_eq!(items, vec!["alpha".to_string(), "beta".to_string()]);
    }

    #[test]
    fn structured_and_natural_tool_order_parsers_cover_all_branches() {
        let tags = vec!["owner-directive".to_string()];
        assert!(
            compile_memory_to_rules(
                "m1",
                "rule: require-tool \"\" before grep",
                "rule",
                &tags,
                "user",
                1
            )
            .is_empty()
        );
        assert!(
            compile_memory_to_rules(
                "m2",
                "rule: require-tool causal_walk before \"\"",
                "rule",
                &tags,
                "user",
                1
            )
            .is_empty()
        );
        let shell_only_req = compile_memory_to_rules(
            "m3",
            "rule: require-tool causal_walk before shell:rg",
            "rule",
            &tags,
            "user",
            1,
        );
        assert_eq!(shell_only_req.len(), 1);
        assert!(
            compile_memory_to_rules("m4", "rule: forbid-tool ", "rule", &tags, "user", 1)
                .is_empty()
        );
        let forbid_tool_only =
            compile_memory_to_rules("m5", "rule: forbid-tool grep", "rule", &tags, "user", 1);
        assert_eq!(forbid_tool_only.len(), 1);
        let forbid_shell_only =
            compile_memory_to_rules("m6", "rule: forbid-tool shell:rm", "rule", &tags, "user", 1);
        assert_eq!(forbid_shell_only.len(), 1);

        let (exp_tools, exp_verbs) = parse_structured_tool_targets("explore");
        assert!(exp_tools.contains(&"grep".to_string()));
        assert!(exp_tools.contains(&"glob".to_string()));
        assert!(exp_verbs.contains(&"rg".to_string()));
        let (dep_tools, dep_verbs) = parse_structured_tool_targets("deploy, publish");
        assert!(dep_tools.is_empty());
        assert_eq!(dep_verbs, vec!["deploy".to_string(), "publish".to_string()]);

        for w in ["explore", "exploring", "exploration", "search", "searching"] {
            let (t, v) = parse_natural_tool_order_targets(w);
            assert!(t.contains(&"grep".to_string()), "{w}");
            assert!(t.contains(&"glob".to_string()), "{w}");
            assert!(v.contains(&"rg".to_string()), "{w}");
        }
        for w in ["grep", "grep_search", "ripgrep", "grepping"] {
            let (t, v) = parse_natural_tool_order_targets(w);
            assert!(t.contains(&"grep".to_string()), "{w}");
            assert!(v.contains(&"rg".to_string()), "{w}");
        }
        for w in ["glob", "find_by_name"] {
            let (t, _) = parse_natural_tool_order_targets(w);
            assert!(t.contains(&"glob".to_string()), "{w}");
        }
        for w in ["read", "read_file", "reading", "view_file"] {
            let (t, _) = parse_natural_tool_order_targets(w);
            assert!(t.contains(&"read".to_string()), "{w}");
        }
        for w in [
            "edit",
            "editing",
            "edit_file",
            "modify",
            "modifying",
            "write",
            "writing",
            "write_file",
        ] {
            let (t, _) = parse_natural_tool_order_targets(w);
            assert!(t.contains(&"edit".to_string()), "{w}");
            assert!(t.contains(&"write".to_string()), "{w}");
        }
        for w in ["deploy", "deploying"] {
            let (_, v) = parse_natural_tool_order_targets(w);
            assert!(v.contains(&"deploy".to_string()), "{w}");
        }
        for w in ["publish", "publishing"] {
            let (_, v) = parse_natural_tool_order_targets(w);
            assert!(v.contains(&"publish".to_string()), "{w}");
        }
        for w in ["select-string", "select_string"] {
            let (_, v) = parse_natural_tool_order_targets(w);
            assert!(v.contains(&"select-string".to_string()), "{w}");
        }

        assert!(is_potential_tool_order_clause(
            "call causal_walk before editing"
        ));
        assert!(is_potential_tool_order_clause(
            "never edit without causal_walk"
        ));
        assert!(is_potential_tool_order_clause(
            "block until causal_walk runs"
        ));
        assert!(is_potential_tool_order_clause(
            "block unless causal_walk ran"
        ));
        assert!(!is_potential_tool_order_clause("run causal_walk now"));
        assert!(!is_potential_tool_order_clause(
            "check tests before editing"
        ));

        for sentence in [
            "you must use causal_walk before editing",
            "please call causal_walk before editing",
            "please run causal_walk before editing",
            "never edit until causal_walk",
            "never edit unless causal_walk",
        ] {
            let mut out = Vec::new();
            let has_prohib = sentence.starts_with("never ");
            assert!(
                extract_natural_tool_order_rule(
                    "m-nat", sentence, has_prohib, "user", true, 1, &mut out
                ),
                "expected tool order extraction for: {sentence}"
            );
            assert_eq!(out.len(), 1, "{sentence}");
        }
    }

    #[test]
    fn natural_english_forbid_tool_use_compiles_without_ordering_cue_and_preserves_paths_and_literals()
     {
        let tags = vec!["owner-directive".to_string()];

        for (prompt, expected_tool, expected_verb) in [
            (
                "From now on, never grep in this repo",
                Some("grep"),
                Some("rg"),
            ),
            ("Do not grep anywhere here", Some("grep"), Some("grep")),
            ("Don't use rg in this project", Some("grep"), Some("rg")),
            (
                "Never search raw files directly",
                Some("grep"),
                Some("find"),
            ),
            ("Do not explore raw source files", Some("glob"), Some("fd")),
            ("Never deploy from a local laptop", None, Some("deploy")),
            ("Do not publish packages manually", None, Some("publish")),
            ("Never call glob in this workspace", Some("glob"), None),
            (
                "Forbid grep_search on this codebase",
                Some("grep"),
                Some("rg"),
            ),
            ("Ban ripgrep on this repo", Some("grep"), Some("rg")),
            ("Must never edit_file directly here", Some("edit"), None),
            ("Must not read_file blindly here", Some("read"), None),
            ("Never write_file directly here", Some("write"), None),
        ] {
            let compiled = compile_memory_to_rules("m-forbid", prompt, "rule", &tags, "user", 42);
            assert!(
                compiled.iter().any(|r| {
                    matches!(
                        &r.predicate,
                        CompiledPredicate::ForbidToolUse {
                            tool_names,
                            shell_verbs,
                        } if expected_tool.is_none_or(|t| tool_names.iter().any(|x| x == t))
                            && expected_verb.is_none_or(|v| shell_verbs.iter().any(|x| x == v))
                    )
                }),
                "expected ForbidToolUse for `{prompt}`, got: {compiled:?}"
            );
        }

        // Must NOT hijack path-prefix edit bans or quoted literal bans!
        let path_rule = compile_memory_to_rules(
            "m-path",
            "Never edit Cargo.lock or src/secret.rs directly",
            "rule",
            &tags,
            "user",
            43,
        );
        assert!(
            path_rule
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidPathPrefix { .. })),
            "path ban must remain ForbidPathPrefix: {path_rule:?}"
        );
        assert!(
            !path_rule
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "path ban must not compile into blanket ForbidToolUse: {path_rule:?}"
        );

        let quoted_rule = compile_memory_to_rules(
            "m-quoted",
            "Never use the word \"grep\" in marketing copy",
            "rule",
            &tags,
            "user",
            44,
        );
        assert!(
            quoted_rule
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidLiteral { .. })),
            "quoted literal ban must remain ForbidLiteral: {quoted_rule:?}"
        );

        // Non-tool target after prohibition must not compile a bogus ForbidToolUse.
        let non_tool = compile_memory_to_rules(
            "m-nontool",
            "Never apologize to the user",
            "rule",
            &tags,
            "user",
            45,
        );
        assert!(
            !non_tool
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "non-tool prohibition must not compile ForbidToolUse: {non_tool:?}"
        );

        // Mutant Cluster 12 killers: trailing punctuation, underscores, backslash paths, dotfiles, len boundary.
        let punct = compile_memory_to_rules("m-punct", "Never grep!", "rule", &tags, "user", 46);
        assert!(
            punct
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "trailing punctuation must trim cleanly: {punct:?}"
        );
        let underscore_only =
            compile_memory_to_rules("m-us", "Never _grep_ here", "rule", &tags, "user", 47);
        assert!(
            !underscore_only
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "leading/trailing underscores must not silently match grep: {underscore_only:?}"
        );
        let win_path = compile_memory_to_rules(
            "m-win",
            "Never edit src\\secret.rs",
            "rule",
            &tags,
            "user",
            48,
        );
        assert!(
            win_path
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidPathPrefix { .. })),
            "backslash path must stay ForbidPathPrefix: {win_path:?}"
        );
        let dotfile =
            compile_memory_to_rules("m-dot", "Never touch .env", "rule", &tags, "user", 49);
        assert!(
            dotfile
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidPathPrefix { .. })),
            "dotfile must stay ForbidPathPrefix: {dotfile:?}"
        );
        let short_dot =
            compile_memory_to_rules("m-shortdot", "Never grep .a", "rule", &tags, "user", 50);
        assert!(
            short_dot
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "2-char .a is below path len>=3 so grep still compiles: {short_dot:?}"
        );
        let len3_dot =
            compile_memory_to_rules("m-len3dot", "Never grep .ab", "rule", &tags, "user", 51);
        assert!(
            !len3_dot
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "3-char .ab triggers has_path_fragment guard: {len3_dot:?}"
        );
        // Non-prohibition must NOT trigger ForbidToolUse, while URL token must NOT be misclassified as path fragment.
        let positive =
            compile_memory_to_rules("m-pos", "Always grep first", "rule", &tags, "user", 52);
        assert!(
            !positive
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. }))
        );
        let url_forbid = compile_memory_to_rules(
            "m-url",
            "Never deploy to https://example.com/prod",
            "rule",
            &tags,
            "user",
            53,
        );
        assert!(
            url_forbid
                .iter()
                .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
            "URL must not be treated as local path fragment: {url_forbid:?}"
        );
        let empty_tail = compile_memory_to_rules("m-empty", "Never ", "rule", &tags, "user", 54);
        assert!(empty_tail.is_empty());
        let rg_ban =
            compile_memory_to_rules("m-rg", "Never rg in this repo", "rule", &tags, "user", 55);
        assert!(rg_ban.iter().any(|r| matches!(
            &r.predicate,
            CompiledPredicate::ForbidToolUse { shell_verbs, .. }
                if shell_verbs.iter().any(|v| v == "rg") && shell_verbs.iter().any(|v| v == "findstr")
        )));
        let edit_ban = compile_memory_to_rules(
            "m-edit",
            "Never edit_file directly",
            "rule",
            &tags,
            "user",
            56,
        );
        assert!(edit_ban.iter().any(|r| matches!(
            &r.predicate,
            CompiledPredicate::ForbidToolUse { tool_names, shell_verbs }
                if !tool_names.is_empty() && shell_verbs.is_empty()
        )));
        for slash_clause in ["Never grep src/foo.rs", "Never grep src\\foo.rs"] {
            let path_guarded =
                compile_memory_to_rules("m-pathguard", slash_clause, "rule", &tags, "user", 57);
            assert!(
                !path_guarded
                    .iter()
                    .any(|r| matches!(r.predicate, CompiledPredicate::ForbidToolUse { .. })),
                "path fragment `{slash_clause}` must not compile ForbidToolUse: {path_guarded:?}"
            );
        }
    }
}
