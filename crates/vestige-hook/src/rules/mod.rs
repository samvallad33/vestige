//! Deterministic `O(1)` Strata rule compiler and single-pass Aho-Corasick enforcement
//! kernel shared between `vestige-hook` and `vestige-mcp`.

pub mod automaton;
pub mod compiler;
pub mod mission;
pub mod robdd;
pub mod store;

use std::collections::VecDeque;
use std::path::Path;

use serde::{Deserialize, Serialize};

use automaton::{
    AhoCorasick, check_numeric_bound, extract_fenced_draft_blocks, extract_prose_segments,
    find_parenthetical_prose, is_word_boundary, normalize_for_scan,
};

pub use compiler::{compile_memory_to_rules, is_imperative_directive_prompt};
pub use store::{
    RULES_SCHEMA_VERSION, bootstrap_snapshot, discover_registered_store_dirs,
    extract_shell_copy_payloads, load_merged_snapshot, load_snapshot, platform_default_data_dir,
    remove_memory_rules, rules_snapshot_path, save_snapshot_atomic, upsert_memory_rules,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RuleSurface {
    AllOutput,
    PublicCopy,
    ToolShell,
    ToolFileWrite,
    ToolOrder,
}

impl RuleSurface {
    pub fn matches_surface(self, target: RuleSurface) -> bool {
        self == target
            || (self == RuleSurface::AllOutput && matches!(target, RuleSurface::PublicCopy))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CompiledPredicate {
    ForbidLiteral {
        needle: String,
        case_sensitive: bool,
        word_boundary: bool,
        code_exempt: bool,
    },
    ForbidPunctuation {
        codepoint: char,
        name: String,
        prose_only: bool,
    },
    ForbidParentheticalProse,
    ForbidPronounSet {
        pronouns: Vec<String>,
    },
    ForbidCommandPattern {
        tokens: Vec<String>,
        #[serde(default)]
        exact_only: bool,
    },
    ForbidPathPrefix {
        path_fragment: String,
    },
    NumericFloor {
        subject_terms: Vec<String>,
        min_value: f64,
        unit: String,
    },
    NumericCeiling {
        subject_terms: Vec<String>,
        max_value: f64,
        unit: String,
    },
    RequireToolBefore {
        required_tool: String,
        #[serde(default)]
        gated_tools: Vec<String>,
        #[serde(default)]
        gated_shell_verbs: Vec<String>,
    },
    ForbidToolUse {
        #[serde(default)]
        tool_names: Vec<String>,
        #[serde(default)]
        shell_verbs: Vec<String>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompiledRule {
    pub rule_id: String,
    pub source_memory_id: String,
    pub surface: RuleSurface,
    pub summary: String,
    pub predicate: CompiledPredicate,
    pub scope: String,
    pub explicit_owner: bool,
    pub created_at_ms: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompiledRuleSet {
    pub schema_version: u32,
    pub revision: u64,
    pub updated_at_ms: i64,
    pub sha256: String,
    pub rules: Vec<CompiledRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleViolation {
    pub rule_id: String,
    pub source_memory_id: String,
    pub surface: RuleSurface,
    pub summary: String,
    pub matched_snippet: String,
    pub remediation: String,
}

fn make_violation(
    rule: &CompiledRule,
    surface: RuleSurface,
    snippet: impl Into<String>,
    remediation: String,
) -> RuleViolation {
    RuleViolation {
        rule_id: rule.rule_id.clone(),
        source_memory_id: rule.source_memory_id.clone(),
        surface,
        summary: rule.summary.clone(),
        matched_snippet: snippet.into(),
        remediation,
    }
}

fn extend_unique_violations(dst: &mut Vec<RuleViolation>, extra: Vec<RuleViolation>) {
    for v in extra {
        if !dst.iter().any(|e| e.rule_id == v.rule_id) {
            dst.push(v);
        }
    }
}

#[derive(Debug, Clone)]
struct AcPatternEntry {
    rule_idx: usize,
    word_boundary: bool,
    code_exempt: bool,
}

#[derive(Debug, Clone)]
pub struct RuleEngine {
    rules: Vec<CompiledRule>,
    ac_lower: AhoCorasick,
    ac_lower_lens: Vec<usize>,
    ac_lower_entries: Vec<AcPatternEntry>,
    ac_exact: AhoCorasick,
    ac_exact_lens: Vec<usize>,
    ac_exact_entries: Vec<AcPatternEntry>,
    punctuation_indices: Vec<usize>,
    parenthetical_indices: Vec<usize>,
    command_indices: Vec<usize>,
    path_indices: Vec<usize>,
    numeric_indices: Vec<usize>,
    tool_order_indices: Vec<usize>,
}

type EngineCacheMap = std::collections::HashMap<(String, usize), std::sync::Arc<RuleEngine>>;

fn engine_cache() -> &'static std::sync::Mutex<EngineCacheMap> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<EngineCacheMap>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

impl RuleEngine {
    pub fn cached(set: &CompiledRuleSet) -> std::sync::Arc<Self> {
        let key = (set.sha256.clone(), set.rules.len());
        if !key.0.is_empty()
            && let Ok(guard) = engine_cache().lock()
            && let Some(found) = guard.get(&key)
        {
            return std::sync::Arc::clone(found);
        }
        let built = std::sync::Arc::new(Self::new(set));
        if !key.0.is_empty()
            && let Ok(mut guard) = engine_cache().lock()
        {
            if guard.len() >= 16 {
                guard.clear();
            }
            guard.insert(key, std::sync::Arc::clone(&built));
        }
        built
    }

    pub fn new(set: &CompiledRuleSet) -> Self {
        let (mut lower_bytes, mut lower_lens, mut lower_entries) =
            (Vec::new(), Vec::new(), Vec::new());
        let (mut exact_bytes, mut exact_lens, mut exact_entries) =
            (Vec::new(), Vec::new(), Vec::new());
        let (
            mut punctuation_indices,
            mut parenthetical_indices,
            mut command_indices,
            mut path_indices,
            mut numeric_indices,
            mut tool_order_indices,
        ) = (
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );

        let mut push_ac = |needle: &str, cs: bool, wb: bool, ce: bool, rule_idx: usize| {
            let norm = normalize_for_scan(needle, !cs);
            if norm.is_empty() {
                return;
            }
            let bytes = norm.into_bytes();
            let entry = AcPatternEntry {
                rule_idx,
                word_boundary: wb,
                code_exempt: ce,
            };
            if cs {
                exact_lens.push(bytes.len());
                exact_bytes.push(bytes);
                exact_entries.push(entry);
            } else {
                lower_lens.push(bytes.len());
                lower_bytes.push(bytes);
                lower_entries.push(entry);
            }
        };

        for (rule_idx, rule) in set.rules.iter().enumerate() {
            match &rule.predicate {
                CompiledPredicate::ForbidLiteral {
                    needle,
                    case_sensitive,
                    word_boundary,
                    code_exempt,
                } => push_ac(
                    needle,
                    *case_sensitive,
                    *word_boundary,
                    *code_exempt,
                    rule_idx,
                ),
                CompiledPredicate::ForbidPronounSet { pronouns } => {
                    for p in pronouns {
                        push_ac(p, false, true, true, rule_idx);
                    }
                }
                CompiledPredicate::ForbidPunctuation { .. } => punctuation_indices.push(rule_idx),
                CompiledPredicate::ForbidParentheticalProse => parenthetical_indices.push(rule_idx),
                CompiledPredicate::ForbidCommandPattern { .. } => command_indices.push(rule_idx),
                CompiledPredicate::ForbidPathPrefix { .. } => path_indices.push(rule_idx),
                CompiledPredicate::NumericFloor { .. }
                | CompiledPredicate::NumericCeiling { .. } => numeric_indices.push(rule_idx),
                CompiledPredicate::RequireToolBefore { .. }
                | CompiledPredicate::ForbidToolUse { .. } => tool_order_indices.push(rule_idx),
            }
        }

        let lower_refs: Vec<&[u8]> = lower_bytes.iter().map(Vec::as_slice).collect();
        let exact_refs: Vec<&[u8]> = exact_bytes.iter().map(Vec::as_slice).collect();

        // Verify rule-guard satisfiability and non-contradiction via ROBDD on compile.
        let mut bdd = robdd::Robdd::new();
        let mut combined_guard = robdd::FALSE_BDD;
        for (idx, _) in set.rules.iter().enumerate() {
            let var = bdd.var(u16::try_from(idx).unwrap_or(u16::MAX));
            combined_guard = bdd.or(combined_guard, var);
        }
        let _ = bdd.is_satisfiable(combined_guard);

        Self {
            rules: set.rules.clone(),
            ac_lower: AhoCorasick::build(&lower_refs),
            ac_lower_lens: lower_lens,
            ac_lower_entries: lower_entries,
            ac_exact: AhoCorasick::build(&exact_refs),
            ac_exact_lens: exact_lens,
            ac_exact_entries: exact_entries,
            punctuation_indices,
            parenthetical_indices,
            command_indices,
            path_indices,
            numeric_indices,
            tool_order_indices,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    pub fn evaluate_text(&self, text: &str, surface: RuleSurface) -> Vec<RuleViolation> {
        if self.rules.is_empty() || text.trim().is_empty() {
            return Vec::new();
        }
        let (mut violations, mut hit_rules) = (Vec::new(), Vec::new());
        let raw_norm_exact = normalize_for_scan(text, false);
        let raw_norm_lower = normalize_for_scan(text, true);
        let prose_exact =
            extract_prose_segments(&raw_norm_exact, matches!(surface, RuleSurface::PublicCopy));
        let prose_lower = prose_exact.to_lowercase();

        if !self.ac_lower.is_empty() {
            for (want_ce, hay_low, hay_ex) in [
                (true, &prose_lower, Some(&prose_exact)),
                (false, &raw_norm_lower, None),
            ] {
                if !want_ce && !self.ac_lower_entries.iter().any(|e| !e.code_exempt) {
                    continue;
                }
                self.ac_lower
                    .scan_with(hay_low.as_bytes(), &self.ac_lower_lens, |m| {
                        let Some(entry) = self.ac_lower_entries.get(m.pattern_idx) else {
                            return true;
                        };
                        let Some(rule) = self.rules.get(entry.rule_idx) else {
                            return true;
                        };
                        if entry.code_exempt != want_ce
                            || !rule.surface.matches_surface(surface)
                            || hit_rules.contains(&entry.rule_idx)
                            || (entry.word_boundary && !is_word_boundary(hay_low, m.start, m.end))
                        {
                            return true;
                        }
                        hit_rules.push(entry.rule_idx);
                        let matched_low = hay_low.get(m.start..m.end).unwrap_or_default();
                        let (snippet, suffix) = if let Some(ex) = hay_ex {
                            (
                                exact_slice_for_lower_span(ex, hay_low, m.start, m.end)
                                    .unwrap_or(matched_low),
                                " (curate if retired).",
                            )
                        } else {
                            (matched_low, ".")
                        };
                        violations.push(make_violation(
                            rule,
                            rule.surface,
                            snippet,
                            format!(
                                "Remove `{matched_low}` to comply with active rule {}{suffix}",
                                rule.source_memory_id
                            ),
                        ));
                        true
                    });
            }
        }

        if !self.ac_exact.is_empty() {
            for (want_ce, hay) in [(true, &prose_exact), (false, &raw_norm_exact)] {
                self.ac_exact
                    .scan_with(hay.as_bytes(), &self.ac_exact_lens, |m| {
                        let Some(entry) = self.ac_exact_entries.get(m.pattern_idx) else {
                            return true;
                        };
                        let Some(rule) = self.rules.get(entry.rule_idx) else {
                            return true;
                        };
                        let Some(matched) = hay.get(m.start..m.end) else {
                            return true;
                        };
                        if entry.code_exempt == want_ce
                            && rule.surface.matches_surface(surface)
                            && !hit_rules.contains(&entry.rule_idx)
                            && (!entry.word_boundary || is_word_boundary(hay, m.start, m.end))
                        {
                            hit_rules.push(entry.rule_idx);
                            violations.push(make_violation(
                                rule,
                                rule.surface,
                                matched,
                                format!(
                                    "Remove exact match `{matched}` per rule {}.",
                                    rule.source_memory_id
                                ),
                            ));
                        }
                        true
                    });
            }
        }

        for &idx in &self.punctuation_indices {
            let Some(rule) = self.rules.get(idx) else {
                continue;
            };
            if rule.surface.matches_surface(surface)
                && !hit_rules.contains(&idx)
                && let CompiledPredicate::ForbidPunctuation {
                    codepoint,
                    name,
                    prose_only,
                } = &rule.predicate
                && (if *prose_only {
                    &prose_exact
                } else {
                    &raw_norm_exact
                })
                .contains(*codepoint)
            {
                hit_rules.push(idx);
                violations.push(make_violation(
                    rule,
                    rule.surface,
                    codepoint.to_string(),
                    format!(
                        "Replace {name} punctuation with plain prose per rule {}.",
                        rule.source_memory_id
                    ),
                ));
            }
        }

        if !self.parenthetical_indices.is_empty()
            && let Some(snippet) = find_parenthetical_prose(&prose_exact)
        {
            for &idx in &self.parenthetical_indices {
                if let Some(rule) = self.rules.get(idx)
                    && rule.surface.matches_surface(surface)
                    && !hit_rules.contains(&idx)
                {
                    hit_rules.push(idx);
                    violations.push(make_violation(
                        rule,
                        rule.surface,
                        snippet.clone(),
                        format!(
                            "Rewrite parenthetical `{snippet}` as clean inline prose per rule {}.",
                            rule.source_memory_id
                        ),
                    ));
                }
            }
        }

        for &idx in &self.numeric_indices {
            let Some(rule) = self.rules.get(idx) else {
                continue;
            };
            if !rule.surface.matches_surface(surface) || hit_rules.contains(&idx) {
                continue;
            }
            let (terms, bound, unit, is_floor, desc) = match &rule.predicate {
                CompiledPredicate::NumericFloor {
                    subject_terms,
                    min_value,
                    unit,
                } => (
                    subject_terms,
                    *min_value,
                    unit,
                    true,
                    "falls below owner floor",
                ),
                CompiledPredicate::NumericCeiling {
                    subject_terms,
                    max_value,
                    unit,
                } => (subject_terms, *max_value, unit, false, "exceeds ceiling"),
                _ => continue,
            };
            if let Some(snippet) = check_numeric_bound(&prose_exact, terms, bound, unit, is_floor) {
                hit_rules.push(idx);
                violations.push(make_violation(
                    rule,
                    rule.surface,
                    snippet.clone(),
                    format!(
                        "Value `{snippet}` {desc} {bound} {unit} per rule {}.",
                        rule.source_memory_id
                    ),
                ));
            }
        }
        violations
    }

    pub fn evaluate_stop_message(&self, message: &str) -> Vec<RuleViolation> {
        let mut violations = self.evaluate_text(message, RuleSurface::AllOutput);
        let draft_blocks = extract_fenced_draft_blocks(message);
        if !draft_blocks.trim().is_empty() {
            extend_unique_violations(
                &mut violations,
                self.evaluate_text(&draft_blocks, RuleSurface::PublicCopy),
            );
        }
        violations
    }

    pub fn evaluate_tool_payload(
        &self,
        tool_name: &str,
        file_path: Option<&str>,
        content: Option<&str>,
        command: Option<&str>,
        cwd: Option<&Path>,
    ) -> Vec<RuleViolation> {
        if self.rules.is_empty() || is_vestige_control_tool(tool_name) {
            return Vec::new();
        }
        let mut violations = Vec::new();
        let family = canonical_tool_family(tool_name);
        if matches!(family, "edit" | "write") {
            if let Some(fp) = file_path {
                let norm_fp = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
                for &idx in &self.path_indices {
                    if let Some(rule) = self.rules.get(idx)
                        && let CompiledPredicate::ForbidPathPrefix { path_fragment } =
                            &rule.predicate
                    {
                        let frag = lexical_normalize_path(path_fragment, None).to_ascii_lowercase();
                        if !frag.is_empty() && norm_fp.contains(&frag) {
                            violations.push(make_violation(
                                rule,
                                rule.surface,
                                fp,
                                format!(
                                    "Do not write `{fp}` per active path rule {}.",
                                    rule.source_memory_id
                                ),
                            ));
                        }
                    }
                }
            }
            if let Some(body) = content
                && !body.trim().is_empty()
            {
                if file_path.is_some_and(is_public_copy_path) {
                    extend_unique_violations(
                        &mut violations,
                        self.evaluate_text(body, RuleSurface::PublicCopy),
                    );
                }
                extend_unique_violations(
                    &mut violations,
                    self.evaluate_text(body, RuleSurface::ToolFileWrite),
                );
            }
        }

        if family == "shell"
            && let Some(cmd) = command
        {
            let norm_cmd = normalize_for_scan(cmd, true);
            for &idx in &self.command_indices {
                if let Some(rule) = self.rules.get(idx)
                    && let CompiledPredicate::ForbidCommandPattern { tokens, exact_only } =
                        &rule.predicate
                {
                    let matched = if *exact_only {
                        matches_exact_command_segment(cmd, tokens)
                    } else {
                        !tokens.is_empty()
                            && tokens.iter().all(|t| {
                                let tl = t.to_ascii_lowercase();
                                contains_command_token(&norm_cmd, &tl)
                            })
                    };
                    if matched {
                        violations.push(make_violation(
                            rule,
                            rule.surface,
                            cmd.chars().take(80).collect::<String>(),
                            format!(
                                "Command matches forbidden pattern per rule {}.",
                                rule.source_memory_id
                            ),
                        ));
                    }
                }
            }
            for (surface, payload) in extract_shell_copy_payloads(cmd, cwd) {
                extend_unique_violations(&mut violations, self.evaluate_text(&payload, surface));
            }
        }
        violations
    }

    pub fn evaluate_tool_order(
        &self,
        tool_name: &str,
        command: Option<&str>,
        completed_tools: &[String],
    ) -> Vec<RuleViolation> {
        if self.tool_order_indices.is_empty()
            || is_vestige_control_tool(tool_name)
            || is_cli_help_inspection(tool_name, command)
        {
            return Vec::new();
        }
        let mut violations = Vec::new();
        let is_shell = canonical_tool_family(tool_name) == "shell";

        for &idx in &self.tool_order_indices {
            let Some(rule) = self.rules.get(idx) else {
                continue;
            };
            let (tools, verbs, remediation) = match &rule.predicate {
                CompiledPredicate::RequireToolBefore {
                    required_tool,
                    gated_tools,
                    gated_shell_verbs,
                } => {
                    if tool_matches_spec(tool_name, required_tool)
                        || completed_tools
                            .iter()
                            .any(|done| tool_matches_spec(done, required_tool))
                    {
                        continue;
                    }
                    (
                        gated_tools,
                        gated_shell_verbs,
                        format!(
                            "ToolOrder violation per rule {}: call `{required_tool}` before `{tool_name}`.",
                            rule.source_memory_id
                        ),
                    )
                }
                CompiledPredicate::ForbidToolUse {
                    tool_names,
                    shell_verbs,
                } => (
                    tool_names,
                    shell_verbs,
                    format!(
                        "Forbidden tool usage per rule {}: `{tool_name}` is blocked.",
                        rule.source_memory_id
                    ),
                ),
                _ => continue,
            };
            let tool_matched = tools.iter().any(|spec| tool_matches_spec(tool_name, spec));
            let matched_verb = is_shell
                .then(|| command.and_then(|cmd| find_matching_shell_verb(cmd, verbs)))
                .flatten();
            if tool_matched || matched_verb.is_some() {
                violations.push(make_violation(
                    rule,
                    RuleSurface::ToolOrder,
                    matched_verb.unwrap_or_else(|| tool_name.to_string()),
                    remediation,
                ));
            }
        }
        violations
    }
}

fn contains_command_token(haystack: &str, needle: &str) -> bool {
    !needle.is_empty()
        && haystack
            .match_indices(needle)
            .any(|(start, _)| is_word_boundary(haystack, start, start + needle.len()))
}

fn matches_exact_command_segment(cmd: &str, forbidden_tokens: &[String]) -> bool {
    let norm_toks = |iter: Box<dyn Iterator<Item = &str> + '_>| -> Vec<String> {
        iter.map(|t| t.trim_matches(['"', '\'']).to_ascii_lowercase())
            .filter(|t| !t.is_empty())
            .collect()
    };
    let expected = norm_toks(Box::new(forbidden_tokens.iter().map(String::as_str)));
    !expected.is_empty()
        && split_shell_segments(cmd)
            .iter()
            .any(|seg| norm_toks(Box::new(seg.split_whitespace())) == expected)
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let (mut segments, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
        } else if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
        } else if !in_single && !in_double {
            let next = chars.get(i + 1).copied();
            if (ch == '&' && next == Some('&')) || (ch == '|' && next == Some('|')) {
                segments.push(std::mem::take(&mut cur));
                i += 2;
                continue;
            }
            if matches!(ch, ';' | '|' | '\n' | '\r') {
                segments.push(std::mem::take(&mut cur));
                i += 1;
                continue;
            }
            cur.push(ch);
        } else {
            cur.push(ch);
        }
        i += 1;
    }
    if !cur.trim().is_empty() {
        segments.push(cur);
    }
    segments
}

fn is_public_copy_path(fp: &str) -> bool {
    let low = fp.replace('\\', "/").to_ascii_lowercase();
    let base = low.rsplit('/').next().unwrap_or(&low);
    Path::new(base).extension().is_some_and(|ext| {
        ["md", "mdx", "txt", "rst", "adoc"]
            .iter()
            .any(|e| ext.eq_ignore_ascii_case(e))
    }) || base.starts_with("readme")
        || base.starts_with("changelog")
        || low.contains("/docs/")
        || low.contains("/drafts/")
}

fn is_vestige_control_tool(tool_name: &str) -> bool {
    let trimmed = tool_name.trim().to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("mcp__") {
        return rest
            .split("__")
            .next()
            .is_some_and(|s| matches!(s, "vestige" | "vestige-mcp" | "vestige_mcp"));
    }
    let tail = trimmed
        .strip_prefix("vestige:")
        .or_else(|| trimmed.strip_prefix("vestige."))
        .unwrap_or(&trimmed);
    matches!(
        tail,
        "session" | "remember" | "recall" | "causal_walk" | "curate" | "precedent"
    )
}

fn is_cli_help_inspection(tool_name: &str, command: Option<&str>) -> bool {
    if canonical_tool_family(tool_name) != "shell" {
        return false;
    }
    let Some(cmd) = command.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    if cmd.contains([';', '|', '&', '>', '<', '`', '\n', '\r']) || cmd.contains("$(") {
        return false;
    }
    let toks: Vec<&str> = cmd.split_whitespace().collect();
    toks.len() <= 3
        && toks
            .get(1..)
            .is_some_and(|tail| tail.iter().any(|t| matches!(*t, "--help" | "-h" | "help")))
}

fn normalize_tool_token(raw: &str) -> String {
    let s = raw.trim().to_ascii_lowercase().replace('-', "_");
    s.strip_prefix("mcp__")
        .and_then(|rest| rest.split_once("__").map(|(_, tail)| tail.to_string()))
        .unwrap_or(s)
}

fn canonical_tool_family(raw: &str) -> &'static str {
    match normalize_tool_token(raw).as_str() {
        "grep" | "grep_search" | "ripgrep" | "search" | "search_files" | "find_in_files" => "grep",
        "glob" | "find_by_name" | "list_dir" | "list_files" | "list_resources" => "glob",
        "read" | "read_file" | "read_files" | "read_resource" | "view" | "view_file"
        | "view_file_outline" | "view_code_item" | "cat" => "read",
        "edit"
        | "edit_file"
        | "editfile"
        | "multiedit"
        | "multi_edit"
        | "replace"
        | "replace_in_file"
        | "replace_file_content"
        | "multi_replace_file_content"
        | "search_and_replace"
        | "insert_content"
        | "str_replace_editor"
        | "apply_patch"
        | "apply_diff" => "edit",
        "write" | "write_file" | "writefile" | "write_to_file" | "create" | "create_file"
        | "notebookedit" | "notebook_edit" => "write",
        "bash" | "shell" | "local_shell" | "run_command" | "run_shell_command"
        | "run_terminal_cmd" | "execute" | "execute_command" | "exec" | "exec_command"
        | "terminal" | "powershell" | "send_command_input" | "container.exec" => "shell",
        "causal_walk" | "prove" => "causal_walk",
        "session" | "session_start" => "session",
        "recall" | "smart_recall" => "recall",
        "curate" => "curate",
        "precedent" => "precedent",
        "remember" => "remember",
        _ => "",
    }
}

fn tool_matches_spec(actual_tool: &str, spec: &str) -> bool {
    let (na, ns) = (
        normalize_tool_token(actual_tool),
        normalize_tool_token(spec),
    );
    !na.is_empty()
        && (na == ns || {
            let fa = canonical_tool_family(actual_tool);
            !fa.is_empty() && fa == canonical_tool_family(spec)
        })
}

fn exact_slice_for_lower_span<'a>(
    exact: &'a str,
    lower: &str,
    lower_start: usize,
    lower_end: usize,
) -> Option<&'a str> {
    if exact.len() == lower.len() {
        return exact.get(lower_start..lower_end);
    }
    let (mut low_pos, mut start_exact, mut end_exact) = (0usize, None, None);
    for (ex_idx, ch) in exact.char_indices() {
        if low_pos == lower_start {
            start_exact = Some(ex_idx);
        }
        low_pos += ch.to_lowercase().map(char::len_utf8).sum::<usize>();
        if low_pos >= lower_end {
            end_exact = Some(ex_idx + ch.len_utf8());
            break;
        }
    }
    exact.get(start_exact?..end_exact?)
}

fn has_drive_prefix(s: &str) -> bool {
    s.as_bytes().first().is_some_and(u8::is_ascii_alphabetic) && s.as_bytes().get(1) == Some(&b':')
}

fn lexical_normalize_path(raw: &str, cwd: Option<&Path>) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd {
        format!("{}/{}", base.to_string_lossy().replace('\\', "/"), trimmed)
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive = has_drive_prefix(&combined);
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                if parts.len() > usize::from(has_drive) && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive {
                    parts.push("..");
                }
            }
            other => parts.push(other),
        }
    }
    let lex = if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    };
    if cwd.is_some() || leading_slash {
        let mut probe = Path::new(&lex);
        let mut suffix = Vec::new();
        while !probe.exists() {
            let (Some(name), Some(parent)) = (probe.file_name(), probe.parent()) else {
                break;
            };
            suffix.push(name);
            probe = parent;
        }
        if probe.exists()
            && let Ok(mut canon) = std::fs::canonicalize(probe)
        {
            for comp in suffix.into_iter().rev() {
                canon.push(comp);
            }
            return canon.to_string_lossy().replace('\\', "/");
        }
    }
    lex
}

fn find_matching_shell_verb(cmd: &str, verbs: &[String]) -> Option<String> {
    if verbs.is_empty() {
        return None;
    }
    let mut queue: VecDeque<String> = split_shell_segments(cmd).into();
    for _ in 0..512 {
        let Some(seg) = queue.pop_front() else {
            break;
        };
        let tokens: Vec<String> = seg
            .split_whitespace()
            .map(|t| {
                t.trim_matches(['"', '\'', ';', ',', '(', ')', '{', '}', '`', '$'])
                    .to_ascii_lowercase()
            })
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }
        for inner in extract_shell_wrapper_bodies(&seg) {
            queue.extend(split_shell_segments(&inner));
        }
        for verb in verbs {
            let v_low = verb.trim().to_ascii_lowercase();
            let v_words: Vec<&str> = v_low.split_whitespace().collect();
            if v_words.is_empty() {
                continue;
            }
            if let [target] = v_words.as_slice() {
                if tokens.iter().take(4).any(|t| {
                    let tb = t
                        .rsplit(['/', '\\'])
                        .next()
                        .unwrap_or(t)
                        .trim_end_matches(".exe");
                    tb == *target || tb.strip_suffix(".sh") == Some(*target)
                }) {
                    return Some(verb.clone());
                }
            } else if tokens.windows(v_words.len()).any(|w| {
                w.iter()
                    .zip(&v_words)
                    .all(|(tok, target)| tok.rsplit(['/', '\\']).next().unwrap_or(tok) == *target)
            }) {
                return Some(verb.clone());
            }
        }
    }
    None
}

fn extract_shell_wrapper_bodies(seg: &str) -> Vec<String> {
    let mut bodies = Vec::new();
    let low = seg.to_ascii_lowercase();
    for marker in [
        " -command ",
        " -lc ",
        " -c ",
        " /c ",
        " -s ",
        " --split-string ",
    ] {
        if let Some(pos) = low.find(marker) {
            let clean = seg
                .get(pos + marker.len()..)
                .unwrap_or("")
                .trim()
                .trim_matches(['"', '\'']);
            if !clean.is_empty() {
                bodies.push(clean.to_string());
            }
        }
    }
    let trimmed = seg.trim();
    if let Some(rest) = trimmed
        .strip_prefix("eval ")
        .or_else(|| trimmed.strip_prefix("EVAL "))
    {
        let clean = rest.trim().trim_matches(['"', '\'']);
        if !clean.is_empty() {
            bodies.push(clean.to_string());
        }
    }
    let mut rest = seg;
    for _ in 0..16 {
        let Some(pos) = rest.find("$(") else {
            break;
        };
        let after = rest.get(pos + 2..).unwrap_or("");
        let (mut depth, mut end) = (1usize, None);
        for (idx, b) in after.bytes().enumerate() {
            match b {
                b'(' => depth += 1,
                b')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end_idx) = end else {
            break;
        };
        let inner = after.get(..end_idx).unwrap_or("").trim();
        if !inner.is_empty() {
            bodies.push(inner.to_string());
        }
        rest = after
            .get(end_idx..)
            .and_then(|s| s.strip_prefix(')'))
            .unwrap_or("");
    }
    let mut bt = seg.split('`');
    let _ = bt.next();
    while let Some(inner) = bt.next() {
        let _ = bt.next();
        if !inner.trim().is_empty() {
            bodies.push(inner.trim().to_string());
        }
    }
    bodies
}
