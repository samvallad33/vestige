//! `vestige-rules` — Zero-bloat deterministic O(1) Strata rule compiler and single-pass
//! Aho-Corasick enforcement kernel shared between `vestige-hook` and `vestige-mcp`.

pub mod automaton;
pub mod compiler;
pub mod mission;
pub mod store;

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

/// Surface class targeted by a compiled rule.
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
        match self {
            RuleSurface::AllOutput => {
                matches!(target, RuleSurface::AllOutput | RuleSurface::PublicCopy)
            }
            RuleSurface::PublicCopy => matches!(target, RuleSurface::PublicCopy),
            RuleSurface::ToolShell => matches!(target, RuleSurface::ToolShell),
            RuleSurface::ToolFileWrite => matches!(target, RuleSurface::ToolFileWrite),
            RuleSurface::ToolOrder => matches!(target, RuleSurface::ToolOrder),
        }
    }
}

/// Deterministic executable predicate compiled from an owner directive or `RULE:` specification.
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

/// Compiled rule entry persisted atomically in `<data_dir>/rules/compiled_rules.json`.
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

/// Versioned snapshot of all active compiled rules.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CompiledRuleSet {
    pub schema_version: u32,
    pub revision: u64,
    pub updated_at_ms: i64,
    pub sha256: String,
    pub rules: Vec<CompiledRule>,
}

/// Deterministic match failure emitted by `RuleEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleViolation {
    pub rule_id: String,
    pub source_memory_id: String,
    pub surface: RuleSurface,
    pub summary: String,
    pub matched_snippet: String,
    pub remediation: String,
}

#[derive(Debug, Clone)]
struct AcPatternEntry {
    rule_idx: usize,
    word_boundary: bool,
    code_exempt: bool,
}

/// Single-pass `O(L)` evaluator built over a `CompiledRuleSet`.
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

impl RuleEngine {
    pub fn new(set: &CompiledRuleSet) -> Self {
        let mut lower_bytes: Vec<Vec<u8>> = Vec::new();
        let mut lower_lens = Vec::new();
        let mut lower_entries = Vec::new();

        let mut exact_bytes: Vec<Vec<u8>> = Vec::new();
        let mut exact_lens = Vec::new();
        let mut exact_entries = Vec::new();

        let mut punctuation_indices = Vec::new();
        let mut parenthetical_indices = Vec::new();
        let mut command_indices = Vec::new();
        let mut path_indices = Vec::new();
        let mut numeric_indices = Vec::new();
        let mut tool_order_indices = Vec::new();

        for (rule_idx, rule) in set.rules.iter().enumerate() {
            match &rule.predicate {
                CompiledPredicate::ForbidLiteral {
                    needle,
                    case_sensitive,
                    word_boundary,
                    code_exempt,
                } => {
                    let norm = normalize_for_scan(needle, !*case_sensitive);
                    if norm.is_empty() {
                        continue;
                    }
                    let bytes = norm.into_bytes();
                    let plen = bytes.len();
                    let entry = AcPatternEntry {
                        rule_idx,
                        word_boundary: *word_boundary,
                        code_exempt: *code_exempt,
                    };
                    if *case_sensitive {
                        exact_lens.push(plen);
                        exact_bytes.push(bytes);
                        exact_entries.push(entry);
                    } else {
                        lower_lens.push(plen);
                        lower_bytes.push(bytes);
                        lower_entries.push(entry);
                    }
                }
                CompiledPredicate::ForbidPronounSet { pronouns } => {
                    for p in pronouns {
                        let norm = normalize_for_scan(p, true);
                        if norm.is_empty() {
                            continue;
                        }
                        let bytes = norm.into_bytes();
                        let plen = bytes.len();
                        lower_lens.push(plen);
                        lower_bytes.push(bytes);
                        lower_entries.push(AcPatternEntry {
                            rule_idx,
                            word_boundary: true,
                            code_exempt: true,
                        });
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

    /// Evaluates text against all active rules targeting `surface` in single-pass `O(L)` time.
    pub fn evaluate_text(&self, text: &str, surface: RuleSurface) -> Vec<RuleViolation> {
        if self.rules.is_empty() || text.trim().is_empty() {
            return Vec::new();
        }
        let mut violations = Vec::new();
        let mut hit_rules: Vec<usize> = Vec::new();

        // Prepare prose-only and raw normalized views lazily when needed.
        let keep_prose_fences = matches!(surface, RuleSurface::PublicCopy);
        let raw_norm_exact = normalize_for_scan(text, false);
        let raw_norm_lower = normalize_for_scan(text, true);
        let prose_exact = extract_prose_segments(&raw_norm_exact, keep_prose_fences);
        let prose_lower = prose_exact.to_lowercase();

        // 1. Case-insensitive Aho-Corasick pass over prose (covers prose-exempt literals & pronouns)
        if !self.ac_lower.is_empty() {
            self.ac_lower
                .scan_with(prose_lower.as_bytes(), &self.ac_lower_lens, |m| {
                    let Some(entry) = self.ac_lower_entries.get(m.pattern_idx) else {
                        return true;
                    };
                    if !entry.code_exempt {
                        return true;
                    }
                    let Some(rule) = self.rules.get(entry.rule_idx) else {
                        return true;
                    };
                    if !rule.surface.matches_surface(surface) || hit_rules.contains(&entry.rule_idx) {
                        return true;
                    }
                    if !entry.word_boundary || is_word_boundary(&prose_lower, m.start, m.end) {
                        hit_rules.push(entry.rule_idx);
                        let matched_lower = prose_lower.get(m.start..m.end).unwrap_or_default();
                        let matched_exact = exact_slice_for_lower_span(&prose_exact, &prose_lower, m.start, m.end)
                            .unwrap_or(matched_lower);
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: rule.surface,
                            summary: rule.summary.clone(),
                            matched_snippet: matched_exact.to_string(),
                            remediation: format!(
                                "Remove `{matched_lower}` to comply with active rule {} (curate if retired).",
                                rule.source_memory_id
                            ),
                        });
                    }
                    true
                });

            // Non-code-exempt literals scan against full raw text.
            if self.ac_lower_entries.iter().any(|e| !e.code_exempt) {
                self.ac_lower
                    .scan_with(raw_norm_lower.as_bytes(), &self.ac_lower_lens, |m| {
                        let Some(entry) = self.ac_lower_entries.get(m.pattern_idx) else {
                            return true;
                        };
                        if entry.code_exempt {
                            return true;
                        }
                        let Some(rule) = self.rules.get(entry.rule_idx) else {
                            return true;
                        };
                        if !rule.surface.matches_surface(surface)
                            || hit_rules.contains(&entry.rule_idx)
                        {
                            return true;
                        }
                        if !entry.word_boundary || is_word_boundary(&raw_norm_lower, m.start, m.end)
                        {
                            hit_rules.push(entry.rule_idx);
                            let matched_raw =
                                raw_norm_lower.get(m.start..m.end).unwrap_or_default();
                            violations.push(RuleViolation {
                                rule_id: rule.rule_id.clone(),
                                source_memory_id: rule.source_memory_id.clone(),
                                surface: rule.surface,
                                summary: rule.summary.clone(),
                                matched_snippet: matched_raw.to_string(),
                                remediation: format!(
                                    "Remove `{matched_raw}` to comply with active rule {}.",
                                    rule.source_memory_id
                                ),
                            });
                        }
                        true
                    });
            }
        }

        // 2. Case-sensitive Aho-Corasick pass (separate prose vs raw haystacks so offsets always match)
        if !self.ac_exact.is_empty() {
            for (want_code_exempt, hay) in [(true, &prose_exact), (false, &raw_norm_exact)] {
                self.ac_exact
                    .scan_with(hay.as_bytes(), &self.ac_exact_lens, |m| {
                        let Some(entry) = self.ac_exact_entries.get(m.pattern_idx) else {
                            return true;
                        };
                        if entry.code_exempt != want_code_exempt {
                            return true;
                        }
                        let Some(rule) = self.rules.get(entry.rule_idx) else {
                            return true;
                        };
                        if !rule.surface.matches_surface(surface)
                            || hit_rules.contains(&entry.rule_idx)
                        {
                            return true;
                        }
                        let Some(matched_exact) = hay.get(m.start..m.end) else {
                            return true;
                        };
                        if !entry.word_boundary || is_word_boundary(hay, m.start, m.end) {
                            hit_rules.push(entry.rule_idx);
                            violations.push(RuleViolation {
                                rule_id: rule.rule_id.clone(),
                                source_memory_id: rule.source_memory_id.clone(),
                                surface: rule.surface,
                                summary: rule.summary.clone(),
                                matched_snippet: matched_exact.to_string(),
                                remediation: format!(
                                    "Remove exact match `{matched_exact}` per rule {}.",
                                    rule.source_memory_id
                                ),
                            });
                        }
                        true
                    });
            }
        }

        // 3. Punctuation checks
        for &idx in &self.punctuation_indices {
            let Some(rule) = self.rules.get(idx) else {
                continue;
            };
            if !rule.surface.matches_surface(surface) || hit_rules.contains(&idx) {
                continue;
            }
            if let CompiledPredicate::ForbidPunctuation {
                codepoint,
                name,
                prose_only,
            } = &rule.predicate
            {
                let hay = if *prose_only {
                    &prose_exact
                } else {
                    &raw_norm_exact
                };
                if hay.contains(*codepoint) {
                    hit_rules.push(idx);
                    violations.push(RuleViolation {
                        rule_id: rule.rule_id.clone(),
                        source_memory_id: rule.source_memory_id.clone(),
                        surface: rule.surface,
                        summary: rule.summary.clone(),
                        matched_snippet: codepoint.to_string(),
                        remediation: format!(
                            "Replace {name} punctuation with plain prose per rule {}.",
                            rule.source_memory_id
                        ),
                    });
                }
            }
        }

        // 4. Parenthetical prose check
        if !self.parenthetical_indices.is_empty() {
            let paren_snippet = find_parenthetical_prose(&prose_exact);
            if let Some(snippet) = paren_snippet {
                for &idx in &self.parenthetical_indices {
                    let Some(rule) = self.rules.get(idx) else {
                        continue;
                    };
                    if rule.surface.matches_surface(surface) && !hit_rules.contains(&idx) {
                        hit_rules.push(idx);
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: rule.surface,
                            summary: rule.summary.clone(),
                            matched_snippet: snippet.clone(),
                            remediation: format!(
                                "Rewrite parenthetical `{snippet}` as clean inline prose per rule {}.",
                                rule.source_memory_id
                            ),
                        });
                    }
                }
            }
        }

        // 5. Numeric bounds (checked against full normalized prose)
        for &idx in &self.numeric_indices {
            let Some(rule) = self.rules.get(idx) else {
                continue;
            };
            if !rule.surface.matches_surface(surface) || hit_rules.contains(&idx) {
                continue;
            }
            match &rule.predicate {
                CompiledPredicate::NumericFloor {
                    subject_terms,
                    min_value,
                    unit,
                } => {
                    if let Some(snippet) =
                        check_numeric_bound(&prose_exact, subject_terms, *min_value, unit, true)
                    {
                        hit_rules.push(idx);
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: rule.surface,
                            summary: rule.summary.clone(),
                            matched_snippet: snippet.clone(),
                            remediation: format!(
                                "Value `{snippet}` falls below owner floor {min_value} {unit} per rule {}.",
                                rule.source_memory_id
                            ),
                        });
                    }
                }
                CompiledPredicate::NumericCeiling {
                    subject_terms,
                    max_value,
                    unit,
                } => {
                    if let Some(snippet) =
                        check_numeric_bound(&prose_exact, subject_terms, *max_value, unit, false)
                    {
                        hit_rules.push(idx);
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: rule.surface,
                            summary: rule.summary.clone(),
                            matched_snippet: snippet.clone(),
                            remediation: format!(
                                "Value `{snippet}` exceeds ceiling {max_value} {unit} per rule {}.",
                                rule.source_memory_id
                            ),
                        });
                    }
                }
                _ => {}
            }
        }

        violations
    }

    /// Evaluates assistant `Stop` output: checks `AllOutput` on the full reply PLUS `PublicCopy`
    /// inside any fenced draft blocks (`markdown`, `text`, `draft`, `email`, etc.).
    pub fn evaluate_stop_message(&self, message: &str) -> Vec<RuleViolation> {
        let mut violations = self.evaluate_text(message, RuleSurface::AllOutput);
        let draft_blocks = extract_fenced_draft_blocks(message);
        if !draft_blocks.trim().is_empty() {
            let extra = self.evaluate_text(&draft_blocks, RuleSurface::PublicCopy);
            for v in extra {
                if !violations.iter().any(|e| e.rule_id == v.rule_id) {
                    violations.push(v);
                }
            }
        }
        violations
    }

    /// Evaluates an outbound `PreToolUse` payload (write/edit, bash, `gh`, `git commit`, etc.).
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
        // File write / edit evaluation
        let family = canonical_tool_family(tool_name);
        let is_write = matches!(family, "edit" | "write");
        if is_write {
            if let Some(fp) = file_path {
                let norm_fp = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
                for &idx in &self.path_indices {
                    let Some(rule) = self.rules.get(idx) else {
                        continue;
                    };
                    if let CompiledPredicate::ForbidPathPrefix { path_fragment } = &rule.predicate {
                        let frag = lexical_normalize_path(path_fragment, None).to_ascii_lowercase();
                        if !frag.is_empty() && norm_fp.contains(&frag) {
                            violations.push(RuleViolation {
                                rule_id: rule.rule_id.clone(),
                                source_memory_id: rule.source_memory_id.clone(),
                                surface: rule.surface,
                                summary: rule.summary.clone(),
                                matched_snippet: fp.to_string(),
                                remediation: format!(
                                    "Do not write `{fp}` per active path rule {}.",
                                    rule.source_memory_id
                                ),
                            });
                        }
                    }
                }
            }
            if let Some(body) = content
                && !body.trim().is_empty()
            {
                if file_path.is_some_and(is_public_copy_path) {
                    for v in self.evaluate_text(body, RuleSurface::PublicCopy) {
                        if !violations.iter().any(|e| e.rule_id == v.rule_id) {
                            violations.push(v);
                        }
                    }
                }
                for v in self.evaluate_text(body, RuleSurface::ToolFileWrite) {
                    if !violations.iter().any(|e| e.rule_id == v.rule_id) {
                        violations.push(v);
                    }
                }
            }
        }

        // Shell command & outbound copy (`gh issue`, `gh pr`, `git commit`) evaluation
        let is_shell = family == "shell";
        if is_shell && let Some(cmd) = command {
            let norm_cmd = normalize_for_scan(cmd, true);
            for &idx in &self.command_indices {
                let Some(rule) = self.rules.get(idx) else {
                    continue;
                };
                if let CompiledPredicate::ForbidCommandPattern { tokens, exact_only } =
                    &rule.predicate
                {
                    let matched = if *exact_only {
                        matches_exact_command_segment(cmd, tokens)
                    } else {
                        !tokens.is_empty()
                            && tokens.iter().all(|t| {
                                let tl = t.to_ascii_lowercase();
                                !tl.is_empty() && norm_cmd.contains(&tl)
                            })
                    };
                    if matched {
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: rule.surface,
                            summary: rule.summary.clone(),
                            matched_snippet: cmd.chars().take(80).collect(),
                            remediation: format!(
                                "Command matches forbidden pattern per rule {}.",
                                rule.source_memory_id
                            ),
                        });
                    }
                }
            }

            // Check any inline copy flags on `gh` or `git commit`
            for (surface, payload) in extract_shell_copy_payloads(cmd, cwd) {
                for v in self.evaluate_text(&payload, surface) {
                    if !violations.iter().any(|e| e.rule_id == v.rule_id) {
                        violations.push(v);
                    }
                }
            }
        }

        violations
    }

    /// Deterministically checks `RequireToolBefore` and `ForbidToolUse` predicates against `tool_name`,
    /// optional shell `command`, and the session's canonical `completed_tools`.
    ///
    /// **Bateson Double-Bind Solver (`#904`):** Canonical Vestige remediation tools (`session`,
    /// `causal_walk`, `recall`, `curate`, `remember`, `precedent`) and CLI `--help` / `-h`
    /// inspection commands are unconditionally exempt from `ToolOrder` blocks so conflicting
    /// rules can never trap an agent in an unsatisfiable Catch-22 deadlock.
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
            match &rule.predicate {
                CompiledPredicate::RequireToolBefore {
                    required_tool,
                    gated_tools,
                    gated_shell_verbs,
                } => {
                    if tool_matches_spec(tool_name, required_tool) {
                        continue;
                    }
                    let satisfied = completed_tools
                        .iter()
                        .any(|done| tool_matches_spec(done, required_tool));
                    if satisfied {
                        continue;
                    }
                    let tool_matched = gated_tools
                        .iter()
                        .any(|spec| tool_matches_spec(tool_name, spec));
                    let matched_verb = if is_shell {
                        command.and_then(|cmd| find_matching_shell_verb(cmd, gated_shell_verbs))
                    } else {
                        None
                    };
                    if tool_matched || matched_verb.is_some() {
                        let snippet = matched_verb.unwrap_or_else(|| tool_name.to_string());
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: RuleSurface::ToolOrder,
                            summary: rule.summary.clone(),
                            matched_snippet: snippet,
                            remediation: format!(
                                "ToolOrder violation per rule {}: call `{}` before `{}`.",
                                rule.source_memory_id, required_tool, tool_name
                            ),
                        });
                    }
                }
                CompiledPredicate::ForbidToolUse {
                    tool_names,
                    shell_verbs,
                } => {
                    let tool_matched = tool_names
                        .iter()
                        .any(|spec| tool_matches_spec(tool_name, spec));
                    let matched_verb = if is_shell {
                        command.and_then(|cmd| find_matching_shell_verb(cmd, shell_verbs))
                    } else {
                        None
                    };
                    if tool_matched || matched_verb.is_some() {
                        let snippet = matched_verb.unwrap_or_else(|| tool_name.to_string());
                        violations.push(RuleViolation {
                            rule_id: rule.rule_id.clone(),
                            source_memory_id: rule.source_memory_id.clone(),
                            surface: RuleSurface::ToolOrder,
                            summary: rule.summary.clone(),
                            matched_snippet: snippet,
                            remediation: format!(
                                "Forbidden tool usage per rule {}: `{}` is blocked.",
                                rule.source_memory_id, tool_name
                            ),
                        });
                    }
                }
                _ => {}
            }
        }

        violations
    }
}

fn matches_exact_command_segment(cmd: &str, forbidden_tokens: &[String]) -> bool {
    if forbidden_tokens.is_empty() {
        return false;
    }
    let expected: Vec<String> = forbidden_tokens
        .iter()
        .map(|t| {
            t.trim_matches(|c: char| c == '"' || c == '\'')
                .to_ascii_lowercase()
        })
        .filter(|t| !t.is_empty())
        .collect();
    if expected.is_empty() {
        return false;
    }
    for seg in split_shell_segments(cmd) {
        let seg_tokens: Vec<String> = seg
            .split_whitespace()
            .map(|t| {
                t.trim_matches(|c: char| c == '"' || c == '\'')
                    .to_ascii_lowercase()
            })
            .filter(|t| !t.is_empty())
            .collect();
        if seg_tokens == expected {
            return true;
        }
    }
    false
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let mut segments = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
            i += 1;
            continue;
        }
        if !in_single && !in_double {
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
        }
        cur.push(ch);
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
        ext.eq_ignore_ascii_case("md")
            || ext.eq_ignore_ascii_case("mdx")
            || ext.eq_ignore_ascii_case("txt")
            || ext.eq_ignore_ascii_case("rst")
            || ext.eq_ignore_ascii_case("adoc")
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
    if let Some(rest) = trimmed
        .strip_prefix("vestige:")
        .or_else(|| trimmed.strip_prefix("vestige."))
    {
        return matches!(
            rest,
            "session" | "remember" | "recall" | "causal_walk" | "curate" | "precedent"
        );
    }
    matches!(
        trimmed.as_str(),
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
    let mut s = raw.trim().to_ascii_lowercase().replace('-', "_");
    if let Some(rest) = s.strip_prefix("mcp__")
        && let Some((_, tail)) = rest.split_once("__")
    {
        s = tail.to_string();
    }
    s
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
    let norm_actual = normalize_tool_token(actual_tool);
    let norm_spec = normalize_tool_token(spec);
    if norm_actual.is_empty() {
        return false;
    }
    if norm_actual == norm_spec {
        return true;
    }
    let fam_actual = canonical_tool_family(actual_tool);
    let fam_spec = canonical_tool_family(spec);
    !fam_actual.is_empty() && fam_actual == fam_spec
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
    let mut low_pos = 0usize;
    let mut start_exact = None;
    let mut end_exact = None;
    for (ex_idx, ch) in exact.char_indices() {
        if low_pos == lower_start {
            start_exact = Some(ex_idx);
        }
        let low_len: usize = ch.to_lowercase().map(char::len_utf8).sum();
        low_pos += low_len;
        if low_pos >= lower_end {
            end_exact = Some(ex_idx + ch.len_utf8());
            break;
        }
    }
    exact.get(start_exact?..end_exact?)
}

fn lexical_normalize_path(raw: &str, cwd: Option<&Path>) -> String {
    let trimmed = raw.trim().replace('\\', "/");
    let combined = if trimmed.starts_with('/')
        || trimmed.starts_with('~')
        || (trimmed
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphabetic)
            && trimmed.as_bytes().get(1) == Some(&b':'))
    {
        trimmed
    } else if let Some(base) = cwd {
        format!("{}/{}", base.to_string_lossy().replace('\\', "/"), trimmed)
    } else {
        trimmed
    };
    let leading_slash = combined.starts_with('/');
    let has_drive_root = combined
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphabetic)
        && combined.as_bytes().get(1) == Some(&b':');
    let mut parts: Vec<&str> = Vec::new();
    for seg in combined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                let min_parts = usize::from(has_drive_root);
                if parts.len() > min_parts && parts.last().copied() != Some("..") {
                    parts.pop();
                } else if !leading_slash && !has_drive_root {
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
        let p = Path::new(&lex);
        let mut probe = p;
        let mut suffix: Vec<&std::ffi::OsStr> = Vec::new();
        while !probe.exists() {
            let Some(name) = probe.file_name() else {
                break;
            };
            let Some(parent) = probe.parent() else {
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
    let mut queue: std::collections::VecDeque<String> = split_shell_segments(cmd).into();
    for _ in 0..512 {
        let Some(seg) = queue.pop_front() else {
            break;
        };
        let tokens: Vec<String> = seg
            .split_whitespace()
            .map(|t| {
                t.trim_matches(|c: char| {
                    matches!(
                        c,
                        '"' | '\'' | ';' | ',' | '(' | ')' | '{' | '}' | '`' | '$'
                    )
                })
                .to_ascii_lowercase()
            })
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }
        // Unwrap `bash -c`, `pwsh -Command`, `eval`, `env -S`, `$(...)`, and backtick subshells.
        for inner in extract_shell_wrapper_bodies(&seg) {
            queue.extend(split_shell_segments(&inner));
        }
        for verb in verbs {
            let v_low = verb.trim().to_ascii_lowercase();
            if v_low.is_empty() {
                continue;
            }
            let v_words: Vec<&str> = v_low.split_whitespace().collect();
            if let [target] = v_words.as_slice() {
                let target = *target;
                if tokens.iter().take(4).any(|t| {
                    let tb = t
                        .rsplit(['/', '\\'])
                        .next()
                        .unwrap_or(t)
                        .trim_end_matches(".exe");
                    tb == target || tb.strip_suffix(".sh") == Some(target)
                }) {
                    return Some(verb.clone());
                }
            } else if tokens.windows(v_words.len()).any(|w| {
                w.iter().zip(v_words.iter()).all(|(tok, target)| {
                    let tb = tok.rsplit(['/', '\\']).next().unwrap_or(tok);
                    tb == *target
                })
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
            let tail = seg.get(pos + marker.len()..).unwrap_or("").trim();
            let clean = tail.trim_matches(|c: char| c == '"' || c == '\'');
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
        let clean = rest.trim().trim_matches(|c: char| c == '"' || c == '\'');
        if !clean.is_empty() {
            bodies.push(clean.to_string());
        }
    }
    // Extract `$(...)` subshells with a bounded forward scan (immune to cursor-mutation hangs)
    let mut rest = seg;
    for _ in 0..16 {
        let Some(pos) = rest.find("$(") else {
            break;
        };
        let after = rest.get(pos + 2..).unwrap_or("");
        let mut depth = 1usize;
        let mut end = None;
        for (idx, b) in after.bytes().enumerate() {
            if b == b'(' {
                depth += 1;
            } else if b == b')' {
                depth -= 1;
                if depth == 0 {
                    end = Some(idx);
                    break;
                }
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
    // Extract backtick `` `...` `` subshells
    let mut bt = seg.split('`');
    let _ = bt.next();
    while let Some(inner) = bt.next() {
        let _after = bt.next();
        let clean = inner.trim();
        if !clean.is_empty() {
            bodies.push(clean.to_string());
        }
    }
    bodies
}
