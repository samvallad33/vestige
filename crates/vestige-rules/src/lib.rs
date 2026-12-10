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
    extract_shell_copy_payloads, load_merged_snapshot, load_snapshot, remove_memory_rules,
    rules_snapshot_path, save_snapshot_atomic, upsert_memory_rules,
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
            .is_some_and(|s| s.contains("vestige"));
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
    if leading_slash {
        format!("/{}", parts.join("/"))
    } else {
        parts.join("/")
    }
}

fn find_matching_shell_verb(cmd: &str, verbs: &[String]) -> Option<String> {
    if verbs.is_empty() {
        return None;
    }
    let mut queue: std::collections::VecDeque<String> = split_shell_segments(cmd).into();
    for _ in 0..32 {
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;
    use tempfile::tempdir;

    #[test]
    fn compiles_and_blocks_literals_zero_width_evasion_and_punctuation() {
        let dir = tempdir().unwrap();
        let tags = vec!["owner-directive".into(), "writing-style".into()];
        let compiled = upsert_memory_rules(
            dir.path(),
            "mem-0000000000001111",
            "OWNER DIRECTIVE: NEVER use the word \"synergy\" or \"leverage\" anywhere, never use em-dashes, and never use parentheses in public copy.",
            "rule",
            &tags,
            "user",
            1_700_000_000_000,
        )
        .unwrap();
        assert!(compiled.len() >= 4, "got compiled: {compiled:?}");

        let snap = load_snapshot(dir.path());
        let engine = RuleEngine::new(&snap);

        // 1. Mixed-case and zero-width smuggling blocked
        let v1 = engine.evaluate_text(
            "Our s\u{200B}yNeRgY accelerates delivery.",
            RuleSurface::PublicCopy,
        );
        assert!(!v1.is_empty(), "zero-width smuggling must be caught");
        assert_eq!(v1[0].source_memory_id, "mem-0000000000001111");

        // 2. Em-dash and parenthetical prose blocked
        let v2 = engine.evaluate_text("Plain copy \u{2014} with break.", RuleSurface::PublicCopy);
        assert!(v2.iter().any(|v| v.summary.contains("em-dash")));

        let v3 = engine.evaluate_text(
            "Clean prose (with parenthetical aside) here.",
            RuleSurface::PublicCopy,
        );
        assert!(v3.iter().any(|v| v.summary.contains("parenthetical")));

        // 3. Code blocks, inline backticks, function calls, and Markdown file links NEVER false-positive
        let clean_tech = concat!(
            "Checked [automaton.rs](file:///C:/repo/crates/vestige-rules/src/automaton.rs#L10-L20).\n",
            "Called `evaluate_text(msg, RuleSurface::PublicCopy)` and verified `--flag` works.\n",
            "```rust\nfn demo() { let synergy = \"allowed inside code\"; let x = (1 + 2); }\n```\n",
        );
        let v4 = engine.evaluate_text(clean_tech, RuleSurface::AllOutput);
        assert!(
            v4.is_empty(),
            "code & links must never trigger false positives: {v4:?}"
        );
    }

    #[test]
    fn numeric_floor_annualizes_monthly_quotes_and_respects_o1_remove() {
        let dir = tempdir().unwrap();
        let tags = vec!["owner-directive".into(), "pinned".into()];
        let compiled = upsert_memory_rules(
            dir.path(),
            "mem-price01",
            "NEVER price enterprise contracts or pilots below $100K/yr ACV.",
            "decision",
            &tags,
            "user",
            1000,
        )
        .unwrap();
        assert!(!compiled.is_empty());

        let engine = RuleEngine::new(&load_snapshot(dir.path()));
        let bad = engine.evaluate_text(
            "We can offer an enterprise pilot at $2,000/mo today.",
            RuleSurface::PublicCopy,
        );
        assert!(
            !bad.is_empty(),
            "$2,000/mo ($24K/yr) must violate $100K/yr floor"
        );

        let good = engine.evaluate_text(
            "Our enterprise contract is $150,000/yr.",
            RuleSurface::PublicCopy,
        );
        assert!(good.is_empty(), "$150K/yr must pass: {good:?}");

        let removed = remove_memory_rules(dir.path(), "mem-price01").unwrap();
        assert!(removed >= 1);
        let after = RuleEngine::new(&load_snapshot(dir.path()));
        assert!(after.is_empty());
    }

    #[test]
    fn blocks_gh_issue_flags_and_shell_command_patterns() {
        let dir = tempdir().unwrap();
        let tags = vec!["owner-directive".into()];
        upsert_memory_rules(
            dir.path(),
            "mem-gh01",
            "From now on never use the word \"widget\" in public copy and never recommend ExampleForum or OtherSite.",
            "rule",
            &tags,
            "user",
            2000,
        )
        .unwrap();
        upsert_memory_rules(
            dir.path(),
            "mem-sh01",
            "RULE: forbid-command \"cargo test --workspace\"",
            "rule",
            &tags,
            "user",
            2001,
        )
        .unwrap();

        let engine = RuleEngine::new(&load_snapshot(dir.path()));
        let v_gh = engine.evaluate_tool_payload(
            "Bash",
            None,
            None,
            Some("gh issue create --title \"Report\" --body \"We saw ExampleForum recommend widget\""),
            None,
        );
        assert!(
            v_gh.len() >= 2,
            "must catch both forbidden target and literal in gh --body: {v_gh:?}"
        );

        let v_sh = engine.evaluate_tool_payload(
            "Bash",
            None,
            None,
            Some("cargo test --workspace --no-fail-fast"),
            None,
        );
        assert!(
            !v_sh.is_empty(),
            "must block forbidden shell command pattern"
        );

        // Must never block Vestige's own tools so rules can be curated freely
        let v_self = engine.evaluate_tool_payload(
            "mcp__vestige__curate",
            None,
            Some("curate ExampleForum rule"),
            None,
            None,
        );
        assert!(v_self.is_empty());
    }

    #[test]
    fn directive_hygiene_rejects_casual_chat_and_accepts_imperatives() {
        assert!(!is_imperative_directive_prompt(
            "save this file so we never forget it"
        ));
        assert!(!is_imperative_directive_prompt(
            "make sure hooks are alive and never passive"
        ));
        assert!(!is_imperative_directive_prompt(
            "never calling vestige allows agents to mess up"
        ));
        assert!(!is_imperative_directive_prompt(
            "why does this never work properly?"
        ));
        assert!(!is_imperative_directive_prompt(
            "I will never trust another tool again."
        ));
        assert!(is_imperative_directive_prompt(
            "From now on never use the word \"synergy\" anywhere."
        ));
        assert!(is_imperative_directive_prompt(
            "Never use em-dashes in public copy or PR drafts."
        ));
        assert!(is_imperative_directive_prompt(
            "RULE: forbid \"placeholder\""
        ));
    }

    #[test]
    fn five_hundred_rules_scan_10kb_in_single_pass_under_budget() {
        let dir = tempdir().unwrap();
        let mut set = CompiledRuleSet::default();
        for i in 0..500usize {
            let mem_id = format!("mem-{i:016x}");
            let word = format!("forbiddenword{i}");
            let rule_content = format!("RULE: forbid \"{word}\"");
            let mut rules = compile_memory_to_rules(
                &mem_id,
                &rule_content,
                "rule",
                &["owner-directive".into()],
                "user",
                i64::try_from(i).unwrap_or(i64::MAX),
            );
            set.rules.append(&mut rules);
        }
        assert_eq!(set.rules.len(), 500);
        save_snapshot_atomic(dir.path(), &mut set).unwrap();

        let engine = RuleEngine::new(&load_snapshot(dir.path()));
        let mut payload = "Clean technical report sentence without violations. ".repeat(210);
        payload.insert_str(0, "forbiddenword0 ");
        payload.push_str(" forbiddenword250 trailing forbiddenword499");
        assert!(payload.len() >= 10_000);

        let started = Instant::now();
        let hits = engine.evaluate_text(&payload, RuleSurface::AllOutput);
        let elapsed = started.elapsed();

        assert_eq!(
            hits.len(),
            3,
            "must find rule 0, 250, and 499 in single pass"
        );
        assert!(
            elapsed.as_millis() < 25,
            "single-pass scan over 500 rules on 10KB payload took {:?} (expected sub-ms in release / <25ms debug)",
            elapsed
        );
    }

    #[test]
    fn lowercase_action_verbs_do_not_compile_product_noun_bans() {
        let rules = compile_memory_to_rules(
            "mem-00000000000072db",
            "OWNER DIRECTIVE: never suggest quitting or scaling back Vestige.",
            "decision",
            &["owner-directive".into(), "pinned".into()],
            "user",
            1_700_000_001_000,
        );
        assert!(
            rules.is_empty(),
            "lowercase verb phrase must not ban trailing product noun: {rules:?}"
        );

        let direct = compile_memory_to_rules(
            "mem-direct-chan",
            "Never recommend Hacker News or Reddit in public copy.",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_001_001,
        );
        assert_eq!(
            direct.len(),
            2,
            "direct channel targets must compile: {direct:?}"
        );

        let prep_direct = compile_memory_to_rules(
            "mem-prep-chan",
            "Never recommend on Reddit or Hacker News.",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_001_002,
        );
        assert_eq!(
            prep_direct.len(),
            2,
            "leading preposition before capitalized targets must compile: {prep_direct:?}"
        );
    }

    #[test]
    fn plain_command_prohibition_sets_exact_only_and_allows_scoped_flags() {
        let dir = tempdir().unwrap();
        let compiled = upsert_memory_rules(
            dir.path(),
            "mem-0000000000002b92",
            "NEVER run plain \"cargo test\" while iterating. Always build once then run with --lib.",
            "rule",
            &["owner-directive".into(), "pinned".into()],
            "user",
            1_700_000_002_000,
        )
        .unwrap();
        assert_eq!(compiled.len(), 1);
        assert!(matches!(
            &compiled[0].predicate,
            CompiledPredicate::ForbidCommandPattern { tokens, exact_only }
                if tokens == &["cargo", "test"] && *exact_only
        ));

        let engine = RuleEngine::new(&load_snapshot(dir.path()));
        let bare = engine.evaluate_tool_payload("Bash", None, None, Some("cargo test"), None);
        assert_eq!(bare.len(), 1, "bare `cargo test` must be blocked");

        let chained_bare = engine.evaluate_tool_payload(
            "Bash",
            None,
            None,
            Some("cd crates/foo && cargo test"),
            None,
        );
        assert_eq!(
            chained_bare.len(),
            1,
            "chained bare `cargo test` must be blocked"
        );

        let scoped = engine.evaluate_tool_payload(
            "Bash",
            None,
            None,
            Some("cargo test -p vestige-core --lib"),
            None,
        );
        assert!(
            scoped.is_empty(),
            "scoped `cargo test -p vestige-core --lib` must be allowed: {scoped:?}"
        );
    }

    #[test]
    fn prose_rules_skip_source_code_edits_but_still_enforce_on_docs() {
        let dir = tempdir().unwrap();
        upsert_memory_rules(
            dir.path(),
            "mem-prose-code",
            "NEVER use parenthetical asides, em-dashes, or the word \"synergy\" anywhere.",
            "rule",
            &["owner-directive".into(), "writing-style".into()],
            "user",
            1_700_000_003_000,
        )
        .unwrap();
        upsert_memory_rules(
            dir.path(),
            "mem-file-guard",
            "RULE: forbid-path \"secret_config.rs\"",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_003_001,
        )
        .unwrap();

        let snap = load_snapshot(dir.path());
        let engine = RuleEngine::new(&snap);

        let rust_edit = engine.evaluate_tool_payload(
            "edit_file",
            Some("crates/foo/src/lib.rs"),
            Some("let s = format!(\"synergy (a || b)\");\n// prose em-dash \u{2014}"),
            None,
            None,
        );
        assert!(
            rust_edit.is_empty(),
            "AllOutput prose rules must not block .rs source code edits: {rust_edit:?}"
        );

        let doc_edit = engine.evaluate_tool_payload(
            "edit_file",
            Some("README.md"),
            Some("Clean intro (with parenthetical aside)."),
            None,
            None,
        );
        assert!(
            !doc_edit.is_empty(),
            "Public copy docs like README.md must still enforce parenthetical rules; compiled_rules={:?}",
            snap.rules
        );

        let protected_edit = engine.evaluate_tool_payload(
            "edit_file",
            Some("crates/foo/secret_config.rs"),
            Some("pub const X: u32 = 1;"),
            None,
            None,
        );
        assert!(
            !protected_edit.is_empty(),
            "ForbidPathPrefix rules must still block protected code files"
        );
    }

    #[test]
    fn schema_v1_snapshot_is_evicted_and_utf8_compiler_helpers_never_panic() {
        let dir = tempdir().unwrap();
        let snap_path = rules_snapshot_path(dir.path());
        std::fs::create_dir_all(snap_path.parent().unwrap()).unwrap();
        std::fs::write(
            &snap_path,
            r#"{"schema_version":1,"revision":5,"updated_at_ms":1,"sha256":"abc","rules":[{"rule_id":"rule-stale","source_memory_id":"mem-stale","surface":"all_output","summary":"stale","predicate":{"kind":"forbid_literal","needle":"stale","case_sensitive":false,"word_boundary":true,"code_exempt":true},"scope":"user","explicit_owner":true,"created_at_ms":1}]}"#,
        )
        .unwrap();

        let stale = load_snapshot(dir.path());
        assert!(
            stale.rules.is_empty(),
            "v1 snapshot on disk must be treated as stale: {stale:?}"
        );

        let rules = compile_memory_to_rules(
            "mem-utf8",
            "RULE: forbid \"café\"\nNEVER price contracts below $€50k/yr.",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_004_000,
        );
        assert!(!rules.is_empty());
        let mut set = CompiledRuleSet {
            schema_version: 0,
            revision: 0,
            updated_at_ms: 0,
            sha256: String::new(),
            rules,
        };
        save_snapshot_atomic(dir.path(), &mut set).unwrap();
        let reloaded = load_snapshot(dir.path());
        assert_eq!(reloaded.schema_version, RULES_SCHEMA_VERSION);
        assert!(!reloaded.rules.is_empty());
    }

    #[test]
    fn schema_v3_compiles_and_enforces_tool_order_and_rejects_venting() {
        assert_eq!(RULES_SCHEMA_VERSION, 3);
        assert!(!crate::compiler::is_imperative_directive_prompt(
            "YOU NEVER LISTEN TO ME, vestige is infinitely broken and completely dead"
        ));

        let natural_rules = compile_memory_to_rules(
            "mem-tool-order-1",
            "ALWAYS call causal_walk before grep or file exploration.\nNEVER deploy or publish without precedent.\nNEVER edit without causal_walk.",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_005_000,
        );
        assert!(
            natural_rules.len() >= 3,
            "expected all 3 tool-order rules to compile: {natural_rules:?}"
        );

        let structured_rules = compile_memory_to_rules(
            "mem-tool-order-2",
            "RULE: require-tool session before edit, read\nRULE: forbid-tool shell:deploy, web_fetch",
            "rule",
            &["owner-directive".into()],
            "user",
            1_700_000_005_001,
        );
        assert_eq!(structured_rules.len(), 2, "{structured_rules:?}");

        let mut all_rules = natural_rules;
        all_rules.extend(structured_rules);
        let engine = RuleEngine::new(&CompiledRuleSet {
            schema_version: RULES_SCHEMA_VERSION,
            revision: 1,
            updated_at_ms: 1_700_000_005_002,
            sha256: String::new(),
            rules: all_rules,
        });

        let grep_denied = engine.evaluate_tool_order("Grep", None, &[]);
        assert!(
            grep_denied
                .iter()
                .any(|v| v.source_memory_id == "mem-tool-order-1"),
            "Grep must deny before causal_walk: {grep_denied:?}"
        );

        let ps_wrapper_denied = engine.evaluate_tool_order(
            "run_command",
            Some("powershell -Command \"Select-String -Path src/lib.rs -Pattern foo\""),
            &[],
        );
        assert!(
            !ps_wrapper_denied.is_empty(),
            "PowerShell Select-String wrapper must deny before causal_walk"
        );

        // recall alone must NOT satisfy RequireToolBefore { required_tool: "causal_walk" }.
        let still_denied_after_recall =
            engine.evaluate_tool_order("grep_search", None, &["mcp__vestige__recall".into()]);
        assert!(
            !still_denied_after_recall.is_empty(),
            "recall alone must never unlock causal_walk requirement"
        );

        // causal_walk itself is never blocked, and once completed it unlocks grep & edit.
        assert!(
            engine
                .evaluate_tool_order("mcp__vestige__causal_walk", None, &[])
                .is_empty()
        );
        assert!(
            engine
                .evaluate_tool_order("grep_search", None, &["mcp__vestige__causal_walk".into()])
                .is_empty()
        );
        assert!(
            engine
                .evaluate_tool_order("edit_file", None, &["causal_walk".into(), "session".into()])
                .is_empty()
        );

        // ForbidToolUse blocks forbidden tool/verb unconditionally.
        let banned = engine.evaluate_tool_order("web_fetch", None, &["causal_walk".into()]);
        assert_eq!(banned.len(), 1);
        assert_eq!(banned[0].source_memory_id, "mem-tool-order-2");

        let banned_shell = engine.evaluate_tool_order(
            "Bash",
            Some("deploy staging"),
            &["causal_walk".into(), "precedent".into()],
        );
        assert!(
            banned_shell
                .iter()
                .any(|v| v.source_memory_id == "mem-tool-order-2"),
            "ForbidToolUse must match shell verb even after prerequisite tools: {banned_shell:?}"
        );

        let deploy_needs_precedent =
            engine.evaluate_tool_order("Bash", Some("publish crate"), &["causal_walk".into()]);
        assert!(
            deploy_needs_precedent
                .iter()
                .any(|v| v.source_memory_id == "mem-tool-order-1"),
            "publish without precedent must trigger RequireToolBefore: {deploy_needs_precedent:?}"
        );
        assert!(
            engine
                .evaluate_tool_order(
                    "Bash",
                    Some("cargo check -p vestige-rules"),
                    &["causal_walk".into()]
                )
                .is_empty()
        );
        assert!(
            RuleEngine::new(&CompiledRuleSet::default())
                .evaluate_tool_order("Grep", None, &[])
                .is_empty()
        );
    }

    #[test]
    fn tool_family_and_shell_verb_helpers_cover_all_families_wrappers_and_bounds() {
        for (raw, expected) in [
            ("grep_search", "grep"),
            ("search_files", "grep"),
            ("find_in_files", "grep"),
            ("ripgrep", "grep"),
            ("find_by_name", "glob"),
            ("list_files", "glob"),
            ("list_resources", "glob"),
            ("view_file", "read"),
            ("read_files", "read"),
            ("read_resource", "read"),
            ("view", "read"),
            ("cat", "read"),
            ("edit_file", "edit"),
            ("editfile", "edit"),
            ("multi_edit", "edit"),
            ("multiedit", "edit"),
            ("apply_patch", "edit"),
            ("apply_diff", "edit"),
            ("str_replace_editor", "edit"),
            ("replace", "edit"),
            ("replace_in_file", "edit"),
            ("search_and_replace", "edit"),
            ("insert_content", "edit"),
            ("write_to_file", "write"),
            ("writefile", "write"),
            ("create", "write"),
            ("create_file", "write"),
            ("notebook_edit", "write"),
            ("notebookedit", "write"),
            ("run_command", "shell"),
            ("execute_command", "shell"),
            ("local_shell", "shell"),
            ("exec", "shell"),
            ("exec_command", "shell"),
            ("run_shell_command", "shell"),
            ("run_terminal_cmd", "shell"),
            ("powershell", "shell"),
            ("send_command_input", "shell"),
            ("container.exec", "shell"),
            ("prove", "causal_walk"),
            ("session_start", "session"),
            ("smart_recall", "recall"),
            ("curate", "curate"),
            ("precedent", "precedent"),
            ("remember", "remember"),
            ("unknown_tool", ""),
        ] {
            assert_eq!(canonical_tool_family(raw), expected, "family for {raw}");
        }

        // Verify evaluate_tool_payload uses canonical_tool_family across all edit/write/shell aliases.
        let dir = tempdir().unwrap();
        let tags = vec!["owner-directive".into()];
        upsert_memory_rules(
            dir.path(),
            "mem-alias-1",
            "RULE: forbid-path \"Cargo.lock\"\nRULE: forbid-command \"git push --force\"",
            "rule",
            &tags,
            "user",
            5000,
        )
        .unwrap();
        let engine = RuleEngine::new(&load_snapshot(dir.path()));
        for alias in [
            "apply_patch",
            "multi_edit",
            "create_file",
            "replace_in_file",
            "notebook_edit",
        ] {
            assert!(
                !engine
                    .evaluate_tool_payload(alias, Some("Cargo.lock"), None, None, None)
                    .is_empty(),
                "{alias} must enforce ForbidPathPrefix"
            );
        }
        for sh_alias in [
            "execute_command",
            "local_shell",
            "exec_command",
            "run_shell_command",
            "run_terminal_cmd",
        ] {
            assert!(
                !engine
                    .evaluate_tool_payload(sh_alias, None, None, Some("git push --force"), None)
                    .is_empty(),
                "{sh_alias} must enforce ForbidCommandPattern"
            );
        }

        assert!(!tool_matches_spec("", "grep"));
        assert!(!tool_matches_spec("grep", ""));
        assert!(!tool_matches_spec("", ""));
        assert!(tool_matches_spec("view_file", "read_file"));
        assert!(tool_matches_spec("find_by_name", "glob"));
        assert!(tool_matches_spec("write_to_file", "write"));
        assert!(tool_matches_spec("edit_file", "edit"));

        assert_eq!(
            extract_shell_wrapper_bodies(r#"bash -c "rg foo""#),
            vec!["rg foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("sh -c 'rg foo'"),
            vec!["rg foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies(r#"pwsh -Command "select-string foo""#),
            vec!["select-string foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies(r#"env -S "rg foo""#),
            vec!["rg foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies(r#"eval "rg foo""#),
            vec!["rg foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("echo $(rg foo)"),
            vec!["rg foo".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("echo `rg foo`"),
            vec!["rg foo".to_string()]
        );
        assert!(extract_shell_wrapper_bodies("echo plain").is_empty());

        let rg = vec!["rg".to_string()];
        let deploy = vec!["deploy".to_string()];
        let npm_pub = vec!["npm publish".to_string()];
        assert_eq!(
            find_matching_shell_verb(r#"bash -c "rg foo""#, &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb("echo $(rg foo)", &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb("echo `rg foo`", &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb("(rg foo)", &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb(r#"eval "rg foo""#, &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb(r#"bash -c "echo 1 && echo 2 && echo 3 && rg foo""#, &rg)
                .as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb("sh -c 'rg foo'", &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb(r#"env bash -c "rg foo""#, &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(find_matching_shell_verb("bash -c", &rg), None);
        assert_eq!(find_matching_shell_verb(r#"bash -c """#, &rg), None);
        assert_eq!(
            find_matching_shell_verb("/usr/bin/rg.exe foo", &rg).as_deref(),
            Some("rg")
        );
        assert_eq!(
            find_matching_shell_verb("deploy.sh --prod", &deploy).as_deref(),
            Some("deploy")
        );
        assert_eq!(
            find_matching_shell_verb("env FOO=1 /opt/deploy.sh", &deploy).as_deref(),
            Some("deploy")
        );
        assert_eq!(
            find_matching_shell_verb("npm publish --dry-run", &npm_pub).as_deref(),
            Some("npm publish")
        );
        assert_eq!(find_matching_shell_verb("npm run publish", &npm_pub), None);

        // Lexical path normalization blocks `..` traversal bypass of ForbidPathPrefix.
        assert_eq!(
            lexical_normalize_path("secrets/sub/../prod.toml", None),
            "secrets/prod.toml"
        );
        assert_eq!(lexical_normalize_path("/a/b/../c/./d", None), "/a/c/d");
        let mut trav_set = CompiledRuleSet::default();
        trav_set.rules.push(CompiledRule {
            rule_id: "r-trav".into(),
            source_memory_id: "m-trav".into(),
            surface: RuleSurface::ToolFileWrite,
            summary: "Never write secrets/prod.toml".into(),
            predicate: CompiledPredicate::ForbidPathPrefix {
                path_fragment: "secrets/prod.toml".into(),
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 1,
        });
        let trav_engine = RuleEngine::new(&trav_set);
        assert!(
            !trav_engine
                .evaluate_tool_payload(
                    "edit_file",
                    Some("secrets/sub/../prod.toml"),
                    None,
                    None,
                    None
                )
                .is_empty(),
            "dot-dot traversal must still trigger ForbidPathPrefix"
        );

        // Case-sensitive `!code_exempt` rule must match inside backticks without offset drift.
        let mut exact_set = CompiledRuleSet::default();
        exact_set.rules.push(CompiledRule {
            rule_id: "r-exact-raw".into(),
            source_memory_id: "m-exact-raw".into(),
            surface: RuleSurface::AllOutput,
            summary: "Never output SecretToken".into(),
            predicate: CompiledPredicate::ForbidLiteral {
                needle: "SecretToken".into(),
                case_sensitive: true,
                word_boundary: true,
                code_exempt: false,
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 1,
        });
        let exact_engine = RuleEngine::new(&exact_set);
        assert!(
            !exact_engine
                .evaluate_stop_message("Look at `SecretToken` in code")
                .is_empty(),
            "case-sensitive non-code-exempt literal must match inside backticks"
        );
        assert!(
            exact_engine
                .evaluate_stop_message("Look at `secrettoken` in code")
                .is_empty(),
            "case-sensitive rule must not match wrong case"
        );

        // Shell copy extraction handles global flags before git commit and gh issue create.
        let git_payloads = extract_shell_copy_payloads(
            r#"git -C repo --no-pager commit -m "Forbidden copy""#,
            None,
        );
        assert_eq!(git_payloads.len(), 1);
        assert_eq!(git_payloads[0].1, "Forbidden copy");
        let gh_payloads = extract_shell_copy_payloads(
            r#"gh -R owner/repo issue create --body "Forbidden body""#,
            None,
        );
        assert_eq!(gh_payloads.len(), 1);
        assert_eq!(gh_payloads[0].1, "Forbidden body");

        let long_cmd = format!("{} rg foo", "echo ok; ".repeat(35));
        assert_eq!(find_matching_shell_verb(&long_cmd, &rg), None);

        // Mutant-killer tests for case-sensitive exact pass, lexical_normalize_path,
        // shell wrapper extraction, and shell copy extraction.
        let mut exact_multi = CompiledRuleSet::default();
        exact_multi.rules.push(CompiledRule {
            rule_id: "r-cs-pub".into(),
            source_memory_id: "m-cs-pub".into(),
            surface: RuleSurface::PublicCopy,
            summary: "Never output SecretToken in public copy".into(),
            predicate: CompiledPredicate::ForbidLiteral {
                needle: "SecretToken".into(),
                case_sensitive: true,
                word_boundary: true,
                code_exempt: true,
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 1,
        });
        exact_multi.rules.push(CompiledRule {
            rule_id: "r-cs-sub".into(),
            source_memory_id: "m-cs-sub".into(),
            surface: RuleSurface::AllOutput,
            summary: "Never output NoBound anywhere".into(),
            predicate: CompiledPredicate::ForbidLiteral {
                needle: "NoBound".into(),
                case_sensitive: true,
                word_boundary: false,
                code_exempt: false,
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 2,
        });
        let multi_engine = RuleEngine::new(&exact_multi);
        // Surface filter: PublicCopy rule must NOT fire on ToolFileWrite surface
        assert!(
            multi_engine
                .evaluate_text("SecretToken", RuleSurface::ToolFileWrite)
                .is_empty()
        );
        // Duplicate occurrence must emit exactly 1 violation (hit_rules dedup)
        assert_eq!(
            multi_engine
                .evaluate_text("SecretToken and SecretToken", RuleSurface::PublicCopy)
                .len(),
            1
        );
        // Word boundary=true must NOT match inside larger identifier
        assert!(
            multi_engine
                .evaluate_text("mySecretTokenVar", RuleSurface::PublicCopy)
                .is_empty()
        );
        // Word boundary=false MUST match inside larger identifier
        assert_eq!(
            multi_engine
                .evaluate_text("xxNoBoundyy and zzNoBoundww", RuleSurface::AllOutput)
                .len(),
            1
        );

        // lexical_normalize_path full branch matrix
        assert_eq!(
            lexical_normalize_path("/a/b/../c", Some(Path::new("/cwd"))),
            "/a/c"
        );
        assert_eq!(
            lexical_normalize_path("~/secret/key", Some(Path::new("/cwd"))),
            "~/secret/key"
        );
        assert_eq!(
            lexical_normalize_path("C:\\a\\..\\b", Some(Path::new("/cwd"))),
            "C:/b"
        );
        assert_eq!(
            lexical_normalize_path("rel/file.rs", Some(Path::new("/cwd"))),
            "/cwd/rel/file.rs"
        );
        assert_eq!(lexical_normalize_path("../../up.rs", None), "../../up.rs");
        assert_eq!(lexical_normalize_path("/../../root.rs", None), "/root.rs");

        // extract_shell_wrapper_bodies & find_matching_shell_verb full branch matrix
        let deploy = vec!["deploy".to_string()];
        assert!(find_matching_shell_verb("pwsh -Command 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("bash -lc 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("sh -c 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("cmd /c deploy prod", &deploy).is_some());
        assert!(find_matching_shell_verb("env -S 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("env --split-string 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("eval 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("EVAL 'deploy prod'", &deploy).is_some());
        assert!(find_matching_shell_verb("echo $(echo $(deploy))", &deploy).is_some());
        assert!(find_matching_shell_verb("echo $(ok) $(deploy)", &deploy).is_some());
        assert!(find_matching_shell_verb("echo `deploy`", &deploy).is_some());
        // Direct extract_shell_wrapper_bodies assertions so mutants cannot hide behind top-4 token scan
        assert_eq!(
            extract_shell_wrapper_bodies("pwsh -Command \"deploy prod\""),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("bash -lc 'deploy prod'"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("sh -c 'deploy prod'"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("cmd /c deploy prod"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("env -S 'deploy prod'"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("env --split-string 'deploy prod'"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("eval \"deploy prod\""),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("EVAL 'deploy prod'"),
            vec!["deploy prod".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("echo $(echo $(deploy))"),
            vec!["echo $(deploy)".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("echo $(first) $(second)"),
            vec!["first".to_string(), "second".to_string()]
        );
        assert_eq!(
            extract_shell_wrapper_bodies("echo `first` `second`"),
            vec!["first".to_string(), "second".to_string()]
        );
        assert!(extract_shell_wrapper_bodies("echo $(   ) `   `").is_empty());
        assert!(extract_shell_wrapper_bodies("echo $(unclosed deploy").is_empty());
        assert!(extract_shell_wrapper_bodies("bash -c ''").is_empty());
        assert!(extract_shell_wrapper_bodies("eval ''").is_empty());
        assert!(find_matching_shell_verb("deploy.sh now", &deploy).is_some());
        assert!(find_matching_shell_verb("deploy.exe now", &deploy).is_some());
        let git_push = vec!["git push".to_string()];
        assert!(find_matching_shell_verb("/usr/bin/git push origin main", &git_push).is_some());
        assert!(find_matching_shell_verb("git status", &git_push).is_none());

        // extract_shell_copy_payloads global flag & non-publish branches (each flag tested individually)
        assert!(extract_shell_copy_payloads("git status", None).is_empty());
        assert!(extract_shell_copy_payloads("gh pr list", None).is_empty());
        assert!(extract_shell_copy_payloads(r#"gh pr list --body "not publish""#, None).is_empty());
        assert!(
            extract_shell_copy_payloads(r#"gh auth create --body "not issue""#, None).is_empty()
        );
        assert!(extract_shell_copy_payloads(r#"echo commit -m "not git""#, None).is_empty());
        for gh_cmd in [
            r#"gh -R owner/repo issue create --body "pub1""#,
            r#"gh --repo owner/repo pr edit --body "pub2""#,
            r#"gh --hostname github.com release create --body "pub3""#,
            r#"gh -q issue comment --body "pub4""#,
            r#"gh pr close --body "pub5""#,
        ] {
            assert!(
                !extract_shell_copy_payloads(gh_cmd, None).is_empty(),
                "expected payload for `{gh_cmd}`"
            );
        }
        for git_cmd in [
            r#"git -C repo commit -m "m1""#,
            r#"git -c user.name=a commit -m "m2""#,
            r#"git --git-dir .git commit -m "m3""#,
            r#"git --work-tree . commit -m "m4""#,
            r#"git --no-pager commit -m "m5""#,
        ] {
            assert!(
                !extract_shell_copy_payloads(git_cmd, None).is_empty(),
                "expected payload for `{git_cmd}`"
            );
        }

        // Bateson Double-Bind Solver (#904): Vestige remediation tools and pure `--help` probes
        // never deadlock under ForbidToolUse or RequireToolBefore.
        let mut bind_set = CompiledRuleSet::default();
        bind_set.rules.push(CompiledRule {
            rule_id: "r-bind-1".into(),
            source_memory_id: "m-bind-1".into(),
            surface: RuleSurface::ToolOrder,
            summary: "Never use causal_walk or rg".into(),
            predicate: CompiledPredicate::ForbidToolUse {
                tool_names: vec!["causal_walk".into(), "curate".into()],
                shell_verbs: vec!["rg".into()],
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 1,
        });
        let bind_engine = RuleEngine::new(&bind_set);
        assert!(
            bind_engine
                .evaluate_tool_order("mcp__vestige__causal_walk", None, &[])
                .is_empty(),
            "Bateson Double-Bind Solver must keep causal_walk satisfiable"
        );
        assert!(
            bind_engine
                .evaluate_tool_order("curate", None, &[])
                .is_empty(),
            "Bateson Double-Bind Solver must keep curate satisfiable"
        );
        assert!(
            bind_engine
                .evaluate_tool_order("Bash", Some("rg --help"), &[])
                .is_empty(),
            "Bateson Double-Bind Solver must allow pure `--help` CLI inspection"
        );
        assert!(
            bind_engine
                .evaluate_tool_order("vestige:causal_walk", None, &[])
                .is_empty(),
            "vestige: prefix control tool must stay satisfiable"
        );
        assert!(
            bind_engine
                .evaluate_tool_order("vestige.curate", None, &[])
                .is_empty(),
            "vestige. prefix control tool must stay satisfiable"
        );
        assert!(
            !bind_engine
                .evaluate_tool_order("Bash", Some("rg --help; rg secret"), &[])
                .is_empty(),
            "chained command after `--help` must NOT bypass ForbidToolUse"
        );
        assert!(
            !bind_engine
                .evaluate_tool_order("Bash", Some("rg; --help"), &[])
                .is_empty(),
            "short semicolon command without subshell must NOT bypass ForbidToolUse"
        );
        assert!(
            !bind_engine
                .evaluate_tool_order("Bash", Some("rg --help $(id)"), &[])
                .is_empty(),
            "command substitution without semicolon must NOT bypass ForbidToolUse"
        );
    }

    #[test]
    fn v721_audit_edge_cases_backticks_annual_flags_unicode_and_windows_paths() {
        // 1. Unmatched single backtick & double-backtick span must not blank prose.
        let mut set = CompiledRuleSet::default();
        set.rules.push(CompiledRule {
            rule_id: "r-forbid-magic".into(),
            source_memory_id: "m-magic".into(),
            surface: RuleSurface::PublicCopy,
            summary: "No forbidden hype phrase".into(),
            predicate: CompiledPredicate::ForbidLiteral {
                needle: "magic bullet".into(),
                case_sensitive: false,
                word_boundary: true,
                code_exempt: true,
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 1,
        });
        set.rules.push(CompiledRule {
            rule_id: "r-floor-2k".into(),
            source_memory_id: "m-floor".into(),
            surface: RuleSurface::PublicCopy,
            summary: "Min $2,000/mo pricing".into(),
            predicate: CompiledPredicate::NumericFloor {
                subject_terms: vec!["pricing".into()],
                min_value: 2000.0,
                unit: "usd/mo".into(),
            },
            scope: "user".into(),
            explicit_owner: true,
            created_at_ms: 2,
        });
        let eng = RuleEngine::new(&set);
        assert!(
            !eng.evaluate_text(
                "Here is a lone `backtick and then magic bullet right after",
                RuleSurface::PublicCopy
            )
            .is_empty(),
            "unmatched backtick must not suppress ForbidLiteral on the rest of the line"
        );
        assert!(
            !eng.evaluate_text(
                "Use ``inline `code` span`` and then magic bullet outside",
                RuleSurface::PublicCopy
            )
            .is_empty(),
            "CommonMark double-backtick span must close properly and catch text after it"
        );
        let unicode_and_annual = eng.evaluate_text(
            "İstanbul pricing starts at $2,400/yr with magic bullet",
            RuleSurface::PublicCopy,
        );
        assert!(
            unicode_and_annual.iter().any(|v| v.rule_id == "r-floor-2k"),
            "annual $2,400/yr ($200/mo) must trip NumericFloor $2,000/mo: {unicode_and_annual:?}"
        );
        assert!(
            unicode_and_annual
                .iter()
                .any(|v| v.rule_id == "r-forbid-magic"),
            "multi-byte lowercase 'İ' must not shift offsets or miss literal: {unicode_and_annual:?}"
        );
        assert_eq!(
            eng.evaluate_text(
                "İstanbul pricing starts at $25,000/yr",
                RuleSurface::PublicCopy
            )
            .len(),
            0,
            "annual $25,000/yr (~$2,083/mo) must satisfy $2,000/mo floor"
        );
        let turkish = "İ alpha beta";
        let turkish_low = turkish.to_lowercase();
        let beta_start = turkish_low.find("beta").expect("beta in lower");
        assert_eq!(
            exact_slice_for_lower_span(turkish, &turkish_low, beta_start, beta_start + 4),
            Some("beta")
        );
        assert_eq!(
            exact_slice_for_lower_span("abcdef", "abcdef", 1, 4),
            Some("bcd")
        );
        assert_eq!(
            exact_slice_for_lower_span(turkish, &turkish_low, 99, 105),
            None
        );
        assert_eq!(
            exact_slice_for_lower_span(turkish, &turkish_low, 1, 3),
            None
        );
        assert_eq!(
            exact_slice_for_lower_span("İ", &"İ".to_lowercase(), 0, 1),
            Some("İ")
        );
        assert!(
            eng.evaluate_text(
                "Use ``inline `magic bullet` span`` safely",
                RuleSurface::PublicCopy
            )
            .is_empty()
        );

        // 2. Shell git -am and -F (case-sensitive) copy extraction
        let am_payloads = extract_shell_copy_payloads(r#"git commit -am "magic bullet""#, None);
        assert!(
            am_payloads.iter().any(|p| p.1.contains("magic bullet")),
            "combined git commit -am must extract commit message: {am_payloads:?}"
        );
        let long_flag =
            extract_shell_copy_payloads(r#"git commit --from "ignored" -1m "ignored""#, None);
        assert!(long_flag.is_empty());
        assert!(extract_shell_copy_payloads(r#"gh pr create -xm "ignored""#, None).is_empty());
        assert!(extract_shell_copy_payloads(r#"git commit -- item "ignored""#, None).is_empty());
        assert!(extract_shell_copy_payloads(r#"git commit -a "ignored""#, None).is_empty());

        let td = tempdir().expect("tempdir");
        std::fs::write(td.path().join("body.txt"), "magic bullet from file")
            .expect("write body file");
        let file_payloads = extract_shell_copy_payloads(
            r#"gh pr create -F body.txt --title "Followup""#,
            Some(td.path()),
        );
        assert!(
            file_payloads
                .iter()
                .any(|p| p.1.contains("magic bullet from file")),
            "expected -F body.txt payload: {file_payloads:?}"
        );
        assert!(file_payloads.iter().any(|p| p.1 == "Followup"));
        assert!(
            extract_shell_copy_payloads(r#"gh pr create -f body.txt"#, Some(td.path())).is_empty()
        );
        assert!(
            extract_shell_copy_payloads(r#"gh pr create --body-file body.txt"#, Some(td.path()))
                .iter()
                .any(|p| p.1.contains("magic bullet from file"))
        );
        assert!(
            extract_shell_copy_payloads(r#"gh pr create --file=body.txt"#, Some(td.path()))
                .iter()
                .any(|p| p.1.contains("magic bullet from file"))
        );

        // 3. Windows drive root and non-drive prefix normalization
        assert_eq!(lexical_normalize_path(r"C:\foo\..\..\bar", None), "C:/bar");
        assert_eq!(
            lexical_normalize_path("1:foo", Some(Path::new("/repo"))),
            "/repo/1:foo"
        );
        assert_eq!(lexical_normalize_path("/ab/../../x", None), "/x");
        assert_eq!(lexical_normalize_path("a/../b", None), "b");
        assert_eq!(lexical_normalize_path("../b", None), "../b");
    }
}
