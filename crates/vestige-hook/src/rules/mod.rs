//! Deterministic `O(1)` Strata rule compiler and single-pass Aho-Corasick enforcement
//! kernel shared between `vestige-hook` and `vestige-mcp`.

pub mod automaton;
pub mod compiler;
pub mod mission;
pub mod offline;
pub mod payloads;
pub mod prose;
pub mod robdd;
pub mod store;
pub mod waivers;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use automaton::{
    AhoCorasick, check_numeric_bound, extract_fenced_draft_blocks, extract_prose_segments,
    find_parenthetical_prose, is_word_boundary, normalize_for_scan,
};

pub use compiler::{compile_memory_to_rules, is_imperative_directive_prompt};
pub use offline::{
    OfflineRuleContextItem, load_offline_rules_context, offline_rule_matches_cwd,
    render_authoritative_rules_block, rules_context_path, write_offline_rules_context_with_key,
};
pub use payloads::extract_shell_copy_payloads;
pub use prose::{validate_rule_lines, validate_rule_lines_with_authority};
pub use store::{
    RULES_SCHEMA_VERSION, RuleStoreError, bootstrap_snapshot, bootstrap_snapshot_preserving_live,
    discover_registered_store_dirs, load_merged_snapshot, load_snapshot, platform_default_data_dir,
    preserve_corrupt_snapshot_copy, remove_memory_rules, rules_snapshot_path, save_snapshot_atomic,
    try_load_last_good_snapshot, try_load_merged_snapshot, try_load_snapshot, upsert_memory_rules,
};

/// Marks a rule an agent wrote. It is saved, but it is not a rule until the owner approves it.
pub const PROPOSAL_TAG: &str = "law-proposal";

/// True for a proposed rule the owner has not approved.
pub fn is_unapproved_proposal(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| t.trim().eq_ignore_ascii_case(PROPOSAL_TAG))
        && !tags.iter().any(|t| is_authority_tag(t))
}

pub fn is_authority_tag(tag: &str) -> bool {
    matches!(
        tag.trim().to_ascii_lowercase().as_str(),
        "owner-directive" | "owner" | "owner-rule" | "pinned" | "hard-constraint" | "standing-rule"
    )
}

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

    pub fn matches_surface_for_predicate(
        self,
        target: RuleSurface,
        predicate: &CompiledPredicate,
    ) -> bool {
        match predicate {
            CompiledPredicate::ForbidLiteral { .. } => {
                self == target
                    || (self == RuleSurface::AllOutput
                        && matches!(target, RuleSurface::PublicCopy | RuleSurface::ToolFileWrite))
            }
            _ => self.matches_surface(target),
        }
    }

    const fn bdd_var_index(self) -> u16 {
        match self {
            Self::AllOutput => 0,
            Self::PublicCopy => 1,
            Self::ToolShell => 2,
            Self::ToolFileWrite => 3,
            Self::ToolOrder => 4,
        }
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

fn predicate_is_non_vacuous(pred: &CompiledPredicate) -> bool {
    match pred {
        CompiledPredicate::ForbidLiteral { needle, .. } => !needle.trim().is_empty(),
        CompiledPredicate::ForbidPunctuation { .. }
        | CompiledPredicate::ForbidParentheticalProse => true,
        CompiledPredicate::ForbidPronounSet { pronouns } => {
            pronouns.iter().any(|p| !p.trim().is_empty())
        }
        CompiledPredicate::ForbidCommandPattern { tokens, .. } => {
            tokens.iter().any(|t| !t.trim().is_empty())
        }
        CompiledPredicate::ForbidPathPrefix { path_fragment } => !path_fragment.trim().is_empty(),
        CompiledPredicate::NumericFloor { min_value, .. } => min_value.is_finite(),
        CompiledPredicate::NumericCeiling { max_value, .. } => max_value.is_finite(),
        CompiledPredicate::RequireToolBefore {
            required_tool,
            gated_tools,
            gated_shell_verbs,
        } => {
            !required_tool.trim().is_empty()
                && (!gated_tools.is_empty() || !gated_shell_verbs.is_empty())
        }
        CompiledPredicate::ForbidToolUse {
            tool_names,
            shell_verbs,
        } => !tool_names.is_empty() || !shell_verbs.is_empty(),
    }
}

#[derive(Debug, Clone)]
struct AcPatternEntry {
    rule_idx: usize,
    word_boundary: bool,
    code_exempt: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleCompileError(pub robdd::BddError);

impl std::fmt::Display for RuleCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OP-RULES-CORRUPT compile error: {}", self.0)
    }
}

impl std::error::Error for RuleCompileError {}

#[derive(Debug, Clone)]
pub struct RuleEngine {
    rules: Vec<CompiledRule>,
    guard_satisfiable: bool,
    has_bound_conflict: bool,
    compile_error: Option<String>,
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
    pub fn try_cached(set: &CompiledRuleSet) -> Result<std::sync::Arc<Self>, RuleCompileError> {
        let key = (set.sha256.clone(), set.rules.len());
        if !key.0.is_empty()
            && let Ok(guard) = engine_cache().lock()
            && let Some(found) = guard.get(&key)
        {
            return Ok(std::sync::Arc::clone(found));
        }
        let built = std::sync::Arc::new(Self::try_new(set)?);
        if !key.0.is_empty()
            && let Ok(mut guard) = engine_cache().lock()
        {
            if guard.len() >= 16 {
                guard.clear();
            }
            guard.insert(key, std::sync::Arc::clone(&built));
        }
        Ok(built)
    }

    pub fn cached(set: &CompiledRuleSet) -> std::sync::Arc<Self> {
        match Self::try_cached(set) {
            Ok(engine) => engine,
            Err(err) => {
                let mut fallback = Self::new_with_error(set, err.to_string());
                fallback.guard_satisfiable = false;
                std::sync::Arc::new(fallback)
            }
        }
    }

    fn new_with_error(set: &CompiledRuleSet, err: String) -> Self {
        Self {
            rules: set.rules.clone(),
            guard_satisfiable: false,
            has_bound_conflict: false,
            compile_error: Some(err),
            ac_lower: AhoCorasick::build(&[]),
            ac_lower_lens: Vec::new(),
            ac_lower_entries: Vec::new(),
            ac_exact: AhoCorasick::build(&[]),
            ac_exact_lens: Vec::new(),
            ac_exact_entries: Vec::new(),
            punctuation_indices: Vec::new(),
            parenthetical_indices: Vec::new(),
            command_indices: Vec::new(),
            path_indices: Vec::new(),
            numeric_indices: Vec::new(),
            tool_order_indices: Vec::new(),
        }
    }

    pub fn compile_error(&self) -> Option<&str> {
        self.compile_error.as_deref()
    }

    pub fn new(set: &CompiledRuleSet) -> Self {
        Self::try_new(set).unwrap_or_else(|err| Self::new_with_error(set, err.to_string()))
    }

    pub fn try_new(set: &CompiledRuleSet) -> Result<Self, RuleCompileError> {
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

        let mut bdd = robdd::Robdd::new();
        let mut combined_guard = robdd::FALSE_BDD;
        let mut rule_bdds: Vec<robdd::BddId> = Vec::with_capacity(set.rules.len());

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

            let rule_guard = if predicate_is_non_vacuous(&rule.predicate) {
                let surf_var = bdd
                    .try_var(rule.surface.bdd_var_index())
                    .map_err(RuleCompileError)?;
                let rule_var = bdd
                    .try_var(u16::try_from(rule_idx.saturating_add(8)).unwrap_or(u16::MAX))
                    .map_err(RuleCompileError)?;
                bdd.try_and(surf_var, rule_var).map_err(RuleCompileError)?
            } else {
                robdd::FALSE_BDD
            };
            rule_bdds.push(rule_guard);
            combined_guard = bdd
                .try_or(combined_guard, rule_guard)
                .map_err(RuleCompileError)?;
        }

        // Check ROBDD satisfiability across active rule guards and detect contradictory numeric bounds.
        let guard_satisfiable = bdd.is_satisfiable(combined_guard);
        let mut has_bound_conflict = false;
        for (i_pos, &i_idx) in numeric_indices.iter().enumerate() {
            for &j_idx in numeric_indices.iter().skip(i_pos + 1) {
                if let (Some(ri), Some(rj)) = (set.rules.get(i_idx), set.rules.get(j_idx))
                    && ri.scope == rj.scope
                    && ri.surface.matches_surface(rj.surface)
                    && let (
                        CompiledPredicate::NumericFloor {
                            subject_terms: s1,
                            min_value,
                            unit: u1,
                        },
                        CompiledPredicate::NumericCeiling {
                            subject_terms: s2,
                            max_value,
                            unit: u2,
                        },
                    )
                    | (
                        CompiledPredicate::NumericCeiling {
                            subject_terms: s2,
                            max_value,
                            unit: u2,
                        },
                        CompiledPredicate::NumericFloor {
                            subject_terms: s1,
                            min_value,
                            unit: u1,
                        },
                    ) = (&ri.predicate, &rj.predicate)
                    && u1.eq_ignore_ascii_case(u2)
                    && s1 == s2
                    && min_value > max_value
                    && let (Some(&bi), Some(&bj)) = (rule_bdds.get(i_idx), rule_bdds.get(j_idx))
                {
                    let surf_guard = bdd
                        .try_var(ri.surface.bdd_var_index())
                        .map_err(RuleCompileError)?;
                    let pair_guard = bdd.try_and(bi, bj).map_err(RuleCompileError)?;
                    has_bound_conflict |= bdd
                        .try_rules_conflict(surf_guard, pair_guard)
                        .map_err(RuleCompileError)?;
                }
            }
        }

        let lower_refs: Vec<&[u8]> = lower_bytes.iter().map(Vec::as_slice).collect();
        let exact_refs: Vec<&[u8]> = exact_bytes.iter().map(Vec::as_slice).collect();

        Ok(Self {
            rules: set.rules.clone(),
            guard_satisfiable,
            has_bound_conflict,
            compile_error: None,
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
        })
    }

    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// True iff the compiled rule set contains at least one ROBDD-satisfiable active rule guard.
    pub fn is_satisfiable(&self) -> bool {
        self.guard_satisfiable
    }

    /// True iff ROBDD analysis detected contradictory floor/ceiling numeric bounds on identical scope & subject.
    pub fn has_bound_conflict(&self) -> bool {
        self.has_bound_conflict
    }

    pub fn evaluate_text(&self, text: &str, surface: RuleSurface) -> Vec<RuleViolation> {
        if !self.guard_satisfiable || self.rules.is_empty() || text.trim().is_empty() {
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
                            || !rule
                                .surface
                                .matches_surface_for_predicate(surface, &rule.predicate)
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
                            && rule
                                .surface
                                .matches_surface_for_predicate(surface, &rule.predicate)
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
            if rule
                .surface
                .matches_surface_for_predicate(surface, &rule.predicate)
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
                    && rule
                        .surface
                        .matches_surface_for_predicate(surface, &rule.predicate)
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
            if !rule
                .surface
                .matches_surface_for_predicate(surface, &rule.predicate)
                || hit_rules.contains(&idx)
            {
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
        if !self.guard_satisfiable {
            return Vec::new();
        }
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
        self.evaluate_tool_payload_with_old(tool_name, file_path, None, content, command, cwd)
    }

    pub fn evaluate_tool_payload_with_old(
        &self,
        tool_name: &str,
        file_path: Option<&str>,
        old_content: Option<&str>,
        content: Option<&str>,
        command: Option<&str>,
        cwd: Option<&Path>,
    ) -> Vec<RuleViolation> {
        if !self.guard_satisfiable || self.rules.is_empty() || is_vestige_control_tool(tool_name) {
            return Vec::new();
        }
        let mut violations = Vec::new();
        let family = canonical_tool_family(tool_name);
        if matches!(family, "edit" | "write") {
            if let Some(fp) = file_path {
                for &idx in &self.path_indices {
                    if let Some(rule) = self.rules.get(idx)
                        && let CompiledPredicate::ForbidPathPrefix { path_fragment } =
                            &rule.predicate
                        && path_matches_anchored_prefix(fp, path_fragment, cwd)
                    {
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
            if let Some(body) = content
                && !body.trim().is_empty()
            {
                let added = added_lines_only(old_content, body, file_path, cwd);
                if !added.trim().is_empty() {
                    if file_path.is_some_and(|fp| is_public_copy_path_in_cwd(fp, cwd)) {
                        extend_unique_violations(
                            &mut violations,
                            self.evaluate_text(&added, RuleSurface::PublicCopy),
                        );
                    }
                    extend_unique_violations(
                        &mut violations,
                        self.evaluate_text(&added, RuleSurface::ToolFileWrite),
                    );
                }
            }
        }

        if family == "shell"
            && let Some(cmd) = command
        {
            extend_unique_violations(
                &mut violations,
                self.evaluate_text(cmd, RuleSurface::ToolShell),
            );
            let expanded = expand_all_command_segments(cmd);
            if expanded.truncated
                && let Some(&first_idx) = self.command_indices.first()
                && let Some(rule) = self.rules.get(first_idx)
            {
                violations.push(make_violation(
                    rule,
                    rule.surface,
                    cmd.chars().take(80).collect::<String>(),
                    "Shell command exceeded maximum analyzable segment limit; blocked fail-closed."
                        .to_string(),
                ));
            } else {
                for &idx in &self.command_indices {
                    if let Some(rule) = self.rules.get(idx)
                        && let CompiledPredicate::ForbidCommandPattern { tokens, exact_only } =
                            &rule.predicate
                    {
                        let matched = if *exact_only {
                            matches_exact_command_segment_expanded(&expanded.segments, tokens)
                        } else {
                            matches_ast_command_pattern_expanded(&expanded.segments, tokens)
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
        if !self.guard_satisfiable
            || self.tool_order_indices.is_empty()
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

/// Anchors `ForbidPathPrefix` strictly to the repo-relative root (or canonical absolute root if
/// `path_fragment` is absolute), so `"build"` matches `"build/Form.tsx"` and symlink escapes into
/// `"build/..."`, while NEVER false-blocking mid-path `"src/components/build/Form.tsx"`.
fn path_matches_anchored_prefix(fp: &str, path_fragment: &str, cwd: Option<&Path>) -> bool {
    let raw_frag = path_fragment.trim().replace('\\', "/");
    let frag_clean = raw_frag
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if frag_clean.is_empty() {
        return false;
    }

    let norm_fp = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
    let frag_is_abs = raw_frag.starts_with('/') || has_drive_prefix(&raw_frag);
    if frag_is_abs {
        let norm_frag = lexical_normalize_path(&raw_frag, cwd)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        return !norm_frag.is_empty()
            && (norm_fp == norm_frag || norm_fp.starts_with(&format!("{norm_frag}/")));
    }

    let mut bases: Vec<String> = Vec::new();
    let mut push_base = |dir: &Path| {
        let b = lexical_normalize_path(&dir.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if !b.is_empty() && !bases.contains(&b) {
            bases.push(b);
        }
    };
    if let Some(base) = cwd {
        push_base(base);
        if let Some(root) = find_git_root_for_path(base) {
            push_base(&root);
        }
    }
    if let Some(fp_parent) = Path::new(&norm_fp).parent()
        && let Some(root) = find_git_root_for_path(fp_parent)
    {
        push_base(&root);
    }

    if bases.is_empty() {
        let repo_rel = lexical_normalize_path(fp, None)
            .trim_start_matches("./")
            .trim_start_matches('/')
            .to_ascii_lowercase();
        return repo_rel == frag_clean || repo_rel.starts_with(&format!("{frag_clean}/"));
    }

    for norm_base in bases {
        let repo_rel = if let Some(stripped) = norm_fp.strip_prefix(&format!("{norm_base}/")) {
            stripped
        } else if norm_fp == norm_base {
            ""
        } else {
            continue;
        };
        if repo_rel == frag_clean || repo_rel.starts_with(&format!("{frag_clean}/")) {
            return true;
        }
    }
    false
}

fn added_lines_only(
    old_content: Option<&str>,
    new_body: &str,
    file_path: Option<&str>,
    cwd: Option<&Path>,
) -> String {
    let baseline_owned: Option<String> = if let Some(old) = old_content {
        Some(old.to_string())
    } else if let Some(fp) = file_path {
        let norm = lexical_normalize_path(fp, cwd);
        let p = Path::new(&norm);
        match std::fs::metadata(p) {
            Ok(meta) if meta.is_file() && meta.len() <= 256 * 1024 => {
                std::fs::read_to_string(p).ok() // SILENT-OK: an unreadable file has no text to check
            }
            _ => None,
        }
    } else {
        None
    };
    let Some(baseline) = baseline_owned else {
        return new_body.to_string();
    };
    if baseline.is_empty() {
        return new_body.to_string();
    }
    let mut old_counts: HashMap<&str, usize> = HashMap::new();
    for line in baseline.lines() {
        let key = line.trim_end_matches('\r');
        *old_counts.entry(key).or_insert(0) += 1;
    }
    let mut added: Vec<&str> = Vec::new();
    for line in new_body.lines() {
        let key = line.trim_end_matches('\r');
        if let Some(cnt) = old_counts.get_mut(key)
            && *cnt > 0
        {
            *cnt -= 1;
            continue;
        }
        added.push(key);
    }
    added.join("\n")
}

#[derive(Clone, Debug)]
struct QuotedWord {
    text: String,
    quoted: bool,
}

fn tokenize_segment_with_quotes(seg: &str) -> Vec<QuotedWord> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_single = false;
    let mut in_double = false;
    let mut saw_quote = false;
    let chars: Vec<char> = seg.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            cur.push(nx);
            i += 2;
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            saw_quote = true;
            i += 1;
            continue;
        }
        if ch == '"' && !in_single {
            in_double = !in_double;
            saw_quote = true;
            i += 1;
            continue;
        }
        if !in_single && !in_double && ch.is_whitespace() {
            if !cur.is_empty() || saw_quote {
                out.push(QuotedWord {
                    text: std::mem::take(&mut cur),
                    quoted: saw_quote,
                });
                saw_quote = false;
            }
            i += 1;
            continue;
        }
        cur.push(ch);
        i += 1;
    }
    if !cur.is_empty() || saw_quote {
        out.push(QuotedWord {
            text: cur,
            quoted: saw_quote,
        });
    }
    out
}

fn exe_base_lower(tok: &str) -> String {
    let norm = tok.replace('\\', "/");
    let leaf = norm.rsplit('/').next().unwrap_or(&norm);
    leaf.strip_suffix(".exe")
        .unwrap_or(leaf)
        .to_ascii_lowercase()
}

fn is_env_var_assign(tok: &str) -> bool {
    tok.split_once('=').is_some_and(|(lhs, _)| {
        !lhs.is_empty()
            && !lhs.starts_with('-')
            && lhs.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    })
}

fn unwrap_leading_command_wrappers(words: &[QuotedWord]) -> &[QuotedWord] {
    let mut idx = 0usize;
    while let Some(w) = words.get(idx) {
        if !w.quoted && is_env_var_assign(&w.text) {
            idx += 1;
            continue;
        }
        let base = exe_base_lower(&w.text);
        if base == "command" {
            let has_v = words
                .iter()
                .skip(idx + 1)
                .take_while(|a| a.text.starts_with('-') && a.text != "--")
                .any(|a| a.text.contains('v') || a.text.contains('V'));
            if has_v {
                break;
            }
        }
        if matches!(
            base.as_str(),
            "env" | "time" | "nice" | "command" | "builtin" | "nohup" | "sudo" | "stdbuf" | "exec"
        ) {
            idx += 1;
            while let Some(arg) = words.get(idx) {
                if arg.text == "--" {
                    idx += 1;
                    break;
                }
                if !arg.quoted && base == "env" && is_env_var_assign(&arg.text) {
                    idx += 1;
                    continue;
                }
                if !arg.text.starts_with('-') {
                    break;
                }
                let takes_val = matches!(
                    (base.as_str(), arg.text.as_str()),
                    ("nice", "-n")
                        | ("sudo", "-u" | "-g" | "-C")
                        | ("env", "-u" | "-C" | "--chdir" | "--unset")
                        | ("stdbuf", "-i" | "-o" | "-e")
                );
                idx += if takes_val { 2 } else { 1 };
            }
            continue;
        }
        if base == "timeout" {
            idx += 1;
            while let Some(arg) = words.get(idx) {
                if !arg.text.starts_with('-') {
                    idx += 1;
                    break;
                }
                idx += if matches!(arg.text.as_str(), "-k" | "-s" | "--kill-after" | "--signal") {
                    2
                } else {
                    1
                };
            }
            continue;
        }
        break;
    }
    words.get(idx..).unwrap_or(&[])
}

struct ExpandedSegments {
    segments: Vec<Vec<QuotedWord>>,
    truncated: bool,
}

fn expand_all_command_segments(cmd: &str) -> ExpandedSegments {
    const MAX_SEGMENTS: usize = 256;
    const MAX_CMD_BYTES: usize = 262_144;
    if cmd.len() > MAX_CMD_BYTES {
        return ExpandedSegments {
            segments: Vec::new(),
            truncated: true,
        };
    }
    let norm = normalize_for_scan(cmd, false);
    let mut queue: VecDeque<String> = split_shell_segments(&norm).into();
    let mut out = Vec::new();
    let mut truncated = false;
    for _ in 0..MAX_SEGMENTS {
        let Some(seg) = queue.pop_front() else {
            break;
        };
        let words = tokenize_segment_with_quotes(&seg);
        let unwrapped = unwrap_leading_command_wrappers(&words);
        if unwrapped.is_empty() {
            continue;
        }
        for inner in extract_shell_wrapper_bodies(unwrapped, &seg) {
            for sub in split_shell_segments(&inner) {
                queue.push_back(sub);
            }
        }
        out.push(unwrapped.to_vec());
    }
    if !queue.is_empty() {
        truncated = true;
    }
    ExpandedSegments {
        segments: out,
        truncated,
    }
}

fn is_message_value_flag(head_base: &str, flag: &str) -> bool {
    matches!(head_base, "git" | "gh")
        && matches!(
            flag,
            "-m" | "--message" | "-t" | "--title" | "-b" | "--body" | "-F" | "--file"
        )
}

fn matches_exact_command_segment_expanded(
    segments: &[Vec<QuotedWord>],
    forbidden_tokens: &[String],
) -> bool {
    let expected: Vec<String> = forbidden_tokens
        .iter()
        .map(|t| t.trim_matches(['"', '\'']).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    if expected.is_empty() {
        return false;
    }
    segments.iter().any(|words| {
        if words.len() != expected.len() {
            return false;
        }
        words.iter().enumerate().all(|(i, w)| {
            let Some(exp) = expected.get(i) else {
                return false;
            };
            if i == 0 {
                exe_base_lower(&w.text) == exe_base_lower(exp)
            } else {
                w.text.to_ascii_lowercase() == *exp
            }
        })
    })
}

/// Evaluates `ForbidCommandPattern` strictly against parsed AST command heads and
/// command/flag tokens, matching quoted subcommands like `gh "pr" merge` while
/// skipping commit/PR message values after `-m`/`--message`.
fn matches_ast_command_pattern_expanded(
    segments: &[Vec<QuotedWord>],
    forbidden_tokens: &[String],
) -> bool {
    let expected: Vec<String> = forbidden_tokens
        .iter()
        .map(|t| t.trim_matches(['"', '\'']).to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect();
    let Some(exp_head) = expected.first() else {
        return false;
    };
    let exp_head_base = exe_base_lower(exp_head);

    segments.iter().any(|words| {
        let Some(actual_head) = words.first() else {
            return false;
        };
        if exe_base_lower(&actual_head.text) != exp_head_base {
            return false;
        }
        let mut cursor = 1usize;
        for req_tok in expected.iter().skip(1) {
            let mut found = false;
            while let Some(w) = words.get(cursor) {
                let prev_is_msg_flag = cursor > 1
                    && words
                        .get(cursor - 1)
                        .is_some_and(|p| is_message_value_flag(&exp_head_base, &p.text));
                cursor += 1;
                if prev_is_msg_flag {
                    continue;
                }
                if w.text.to_ascii_lowercase() == *req_tok {
                    found = true;
                    break;
                }
            }
            if !found {
                return false;
            }
        }
        true
    })
}

fn split_shell_segments(cmd: &str) -> Vec<String> {
    let (mut segments, mut cur) = (Vec::new(), String::new());
    let (mut in_single, mut in_double) = (false, false);
    let chars: Vec<char> = cmd.chars().collect();
    let mut i = 0usize;
    while let Some(&ch) = chars.get(i) {
        if ch == '\\'
            && !in_single
            && let Some(&nx) = chars.get(i + 1)
        {
            cur.push(ch);
            cur.push(nx);
            i += 2;
            continue;
        }
        // ANSI-C `$'...'` quoting: handle `\'` and `\\` without inverting single-quote state.
        if !in_single && !in_double && ch == '$' && chars.get(i + 1) == Some(&'\'') {
            cur.push('$');
            cur.push('\'');
            i += 2;
            while let Some(&ac) = chars.get(i) {
                if ac == '\\'
                    && let Some(&anx) = chars.get(i + 1)
                {
                    cur.push(ac);
                    cur.push(anx);
                    i += 2;
                    continue;
                }
                cur.push(ac);
                i += 1;
                if ac == '\'' {
                    break;
                }
            }
            continue;
        }
        // Unquoted `#` starts a shell comment until end of line; apostrophes inside comments must not hide later lines.
        if !in_single
            && !in_double
            && ch == '#'
            && (i == 0
                || chars
                    .get(i - 1)
                    .is_some_and(|p| p.is_whitespace() || matches!(*p, ';' | '&' | '|' | '(')))
        {
            if cur.trim().is_empty() {
                cur.clear();
            } else {
                segments.push(std::mem::take(&mut cur));
            }
            while let Some(&cc) = chars.get(i) {
                i += 1;
                if cc == '\n' {
                    break;
                }
            }
            continue;
        }
        if ch == '\'' && !in_double {
            in_single = !in_single;
            cur.push(ch);
        } else if ch == '"' && !in_single {
            in_double = !in_double;
            cur.push(ch);
        } else if !in_single && !in_double {
            let next = chars.get(i + 1).copied();
            if (ch == '>' || ch == '<') && next == Some('&') {
                cur.push(ch);
                cur.push('&');
                i += 2;
                continue;
            }
            if ch == '&' && next == Some('>') {
                cur.push('&');
                cur.push('>');
                i += 2;
                continue;
            }
            if (ch == '&' && next == Some('&')) || (ch == '|' && next == Some('|')) {
                if cur.trim().is_empty() {
                    cur.clear();
                } else {
                    segments.push(std::mem::take(&mut cur));
                }
                i += 2;
                continue;
            }
            if matches!(ch, ';' | '|' | '&' | '\n' | '\r' | '(' | ')') {
                if cur.trim().is_empty() {
                    cur.clear();
                } else {
                    segments.push(std::mem::take(&mut cur));
                }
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

pub(crate) fn find_git_root_for_path(start: &Path) -> Option<PathBuf> {
    let abs = if start.exists() {
        std::fs::canonicalize(start).unwrap_or_else(|_| start.to_path_buf())
    } else {
        let mut probe = start;
        let mut ancestor = None;
        for _ in 0..32 {
            if probe.exists() {
                ancestor = Some(probe);
                break;
            }
            let Some(p) = probe.parent() else {
                break;
            };
            probe = p;
        }
        ancestor.map_or_else(
            || start.to_path_buf(),
            |p| std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()),
        )
    };
    let mut cur = abs.as_path();
    for _ in 0..32 {
        if cur.join(".git").exists() {
            let s = cur.to_string_lossy().replace('\\', "/");
            let clean = s.strip_prefix("//?/").unwrap_or(&s);
            return Some(PathBuf::from(clean));
        }
        let Some(parent) = cur.parent() else {
            break;
        };
        cur = parent;
    }
    None
}

pub(crate) fn is_public_copy_path_in_cwd(fp: &str, cwd: Option<&Path>) -> bool {
    let norm_full = lexical_normalize_path(fp, cwd).to_ascii_lowercase();
    let base = norm_full.rsplit('/').next().unwrap_or(&norm_full);
    if [
        "/.gemini/antigravity/brain/",
        "/.vestige/",
        "/.claude/",
        "/.cursor/",
        "/.opencode/",
    ]
    .iter()
    .any(|frag| norm_full.contains(frag))
        || matches!(
            base,
            "agents.md"
                | "claude.md"
                | "gemini.md"
                | "handoff.md"
                | "plan.md"
                | "notes.md"
                | "experiment_log.md"
                | "skeptic_audit.md"
        )
        || base.ends_with("_plan.md")
        || base.ends_with("-plan.md")
    {
        return false;
    }

    let git_root = Path::new(&norm_full)
        .parent()
        .and_then(find_git_root_for_path)
        .or_else(|| cwd.and_then(find_git_root_for_path));
    let rel_for_folder_check = if let Some(root) = git_root {
        let nr = lexical_normalize_path(&root.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(stripped) = norm_full.strip_prefix(&format!("{nr}/")) {
            format!("/{stripped}")
        } else {
            norm_full.clone()
        }
    } else if let Some(c) = cwd {
        let nc = lexical_normalize_path(&c.to_string_lossy(), None)
            .trim_end_matches('/')
            .to_ascii_lowercase();
        if let Some(stripped) = norm_full.strip_prefix(&format!("{nc}/")) {
            format!("/{stripped}")
        } else {
            norm_full.clone()
        }
    } else {
        norm_full.clone()
    };

    if ["/scratch/", "/appdata/local/temp/", "/tmp/"]
        .iter()
        .any(|frag| rel_for_folder_check.contains(frag))
    {
        return false;
    }
    Path::new(base).extension().is_some_and(|ext| {
        ["md", "mdx", "txt", "rst", "adoc"]
            .iter()
            .any(|e| ext.eq_ignore_ascii_case(e))
    }) || base.starts_with("readme")
        || base.starts_with("changelog")
        || rel_for_folder_check.contains("/docs/")
        || rel_for_folder_check.contains("/drafts/")
}

#[cfg_attr(not(test), allow(dead_code, reason = "short form used only by tests"))]
fn is_public_copy_path(fp: &str) -> bool {
    let low = fp.replace('\\', "/").to_ascii_lowercase();
    let base = low.rsplit('/').next().unwrap_or(&low);
    // Internal scratch plans, agent-brain artifacts, temp files, and agent meta-rules are NOT public copy.
    if [
        "/.gemini/antigravity/brain/",
        "/.vestige/",
        "/.claude/",
        "/.cursor/",
        "/.opencode/",
        "/scratch/",
        "/appdata/local/temp/",
        "/tmp/",
    ]
    .iter()
    .any(|frag| low.contains(frag))
        || matches!(
            base,
            "agents.md"
                | "claude.md"
                | "gemini.md"
                | "handoff.md"
                | "plan.md"
                | "notes.md"
                | "experiment_log.md"
                | "skeptic_audit.md"
        )
        || base.ends_with("_plan.md")
        || base.ends_with("-plan.md")
    {
        return false;
    }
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

/// Single shared shell tool list used across `vestige-hook` and `vestige-mcp`.
/// True when an unknown tool's own name says it only reads (`read_text_file`, `getDiagnostics`).
pub fn is_reader_tool(raw: &str) -> bool {
    let low = raw.trim().to_ascii_lowercase();
    let leaf = low.rsplit("__").next().unwrap_or(&low);
    [
        "read", "get", "list", "search", "find", "fetch", "view", "query", "describe", "browser",
    ]
    .iter()
    .any(|p| leaf.starts_with(p))
        && !["write", "edit", "delete", "update", "create", "replace"]
            .iter()
            .any(|p| leaf.contains(p))
}

/// Every string argument of an unknown tool that could name a file, whatever its key is called.
/// Prose (titles, bodies, labels) is skipped: it mentions files without touching them.
pub fn unknown_tool_paths(input: &serde_json::Value) -> Vec<String> {
    fn walk(key: &str, v: &serde_json::Value, depth: u8, out: &mut Vec<String>) {
        match v {
            serde_json::Value::String(raw) => {
                let t = raw.trim();
                let t = t.strip_prefix("file://").unwrap_or(t);
                let path_key = ["path", "file", "uri", "dest", "source", "target", "dir"]
                    .iter()
                    .any(|k| key.contains(k));
                let prose_key = matches!(
                    key,
                    "title"
                        | "body"
                        | "label"
                        | "labels"
                        | "description"
                        | "message"
                        | "text"
                        | "content"
                        | "contents"
                        | "comment"
                        | "summary"
                        | "query"
                        | "prompt"
                );
                if !t.is_empty()
                    && t.len() <= 1024
                    && !t.contains(['\n', '\r'])
                    && !t.contains("://")
                    && t.contains(['/', '\\', '.'])
                    && (path_key || (!prose_key && !t.contains(char::is_whitespace)))
                    && out.len() < 256
                    && !out.iter().any(|p| p == t)
                {
                    out.push(t.to_string());
                }
            }
            serde_json::Value::Array(items) if depth < 8 => {
                for i in items {
                    walk(key, i, depth + 1, out);
                }
            }
            serde_json::Value::Object(map) if depth < 8 => {
                for (k, i) in map {
                    walk(&k.to_ascii_lowercase(), i, depth + 1, out);
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk("", input, 0, &mut out);
    out
}

/// Script text an unknown tool would run (`script`, or `chars` typed into a shell).
pub fn unknown_tool_script(input: &serde_json::Value) -> Option<&str> {
    ["script", "chars"]
        .iter()
        .find_map(|k| input.get(*k).and_then(serde_json::Value::as_str))
        .filter(|s| !s.trim().is_empty())
}

/// Built-in tools of the supported hosts that never write a project file or run a command.
pub fn is_known_host_tool(raw: &str) -> bool {
    let name = raw.trim().to_ascii_lowercase();
    matches!(
        name.as_str(),
        "toolsearch"
            | "tool_search"
            | "ls"
            | "lsp"
            | "bashoutput"
            | "killshell"
            | "killbash"
            | "taskcreate"
            | "taskupdate"
            | "tasklist"
            | "taskget"
            | "taskstop"
            | "taskoutput"
            | "sendmessage"
            | "listmcpresourcestool"
            | "readmcpresourcetool"
            | "readmcpresourcedirtool"
            | "structuredoutput"
            | "pushnotification"
            | "reportfindings"
            | "croncreate"
            | "cronlist"
            | "crondelete"
            | "schedulewakeup"
            | "enterworktree"
            | "exitworktree"
            | "command_status"
            | "task_boundary"
            | "notify_user"
            | "manage_task"
            | "schedule"
            | "list_resources"
            | "read_resource"
            | "invoke_subagent"
            | "define_subagent"
            | "manage_subagents"
            | "send_message"
            | "browser_subagent"
            | "generate_image"
            | "update_plan"
            | "view_image"
            | "spawn_agent"
            | "wait_agent"
            | "close_agent"
            | "resume_agent"
            | "send_input"
            | "request_user_input"
            | "semanticsearch"
            | "codebase_search"
            | "readlints"
            | "read_lints"
    )
}

pub fn is_shell_tool_name(raw: &str) -> bool {
    matches!(
        normalize_tool_token(raw).as_str(),
        "bash"
            | "shell"
            | "shell_command"
            | "local_shell"
            | "exec"
            | "exec_command"
            | "execute"
            | "execute_command"
            | "execute_bash"
            | "container.exec"
            | "run_shell_command"
            | "run_command"
            | "run_commands"
            | "send_command_input"
            | "terminal"
            | "run_terminal_cmd"
            | "powershell"
            | "pwsh"
            | "monitor"
    )
}

fn canonical_tool_family(raw: &str) -> &'static str {
    if is_shell_tool_name(raw) {
        return "shell";
    }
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
    let raw_fwd = raw.trim().replace('\\', "/");
    let trimmed = raw_fwd.strip_prefix("//?/").unwrap_or(&raw_fwd).to_string();
    let combined = if trimmed.starts_with(['/', '~']) || has_drive_prefix(&trimmed) {
        trimmed
    } else if let Some(base) = cwd {
        let base_fwd = base.to_string_lossy().replace('\\', "/");
        let base_clean = base_fwd.strip_prefix("//?/").unwrap_or(&base_fwd);
        format!("{}/{}", base_clean.trim_end_matches('/'), trimmed)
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
    if cwd.is_some() || leading_slash || has_drive {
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
            let s = canon.to_string_lossy().replace('\\', "/");
            return s.strip_prefix("//?/").unwrap_or(&s).to_string();
        }
    }
    lex.strip_prefix("//?/").unwrap_or(&lex).to_string()
}

/// Matches forbidden/gated shell verbs strictly at the unwrapped command head (`FP-43`),
/// never on non-command arguments (`cargo test rg` or `git commit -m "grep"`).
fn find_matching_shell_verb(cmd: &str, verbs: &[String]) -> Option<String> {
    if verbs.is_empty() {
        return None;
    }
    let expanded = expand_all_command_segments(cmd);
    if expanded.truncated {
        return verbs.first().cloned();
    }
    for words in expanded.segments {
        let Some(head_word) = words.first() else {
            continue;
        };
        let head_base = exe_base_lower(&head_word.text);
        let head_no_sh = head_base.strip_suffix(".sh").unwrap_or(&head_base);
        for verb in verbs {
            let v_low = verb.trim().to_ascii_lowercase();
            let v_words: Vec<&str> = v_low.split_whitespace().collect();
            let Some(&first_target) = v_words.first() else {
                continue;
            };
            if head_base != first_target && head_no_sh != first_target {
                continue;
            }
            if v_words.len() == 1 {
                return Some(verb.clone());
            }
            let tail_matches = v_words.iter().skip(1).enumerate().all(|(offset, &target)| {
                words
                    .get(offset + 1)
                    .is_some_and(|w| exe_base_lower(&w.text) == target)
            });
            if tail_matches {
                return Some(verb.clone());
            }
        }
    }
    None
}

fn extract_shell_wrapper_bodies(unwrapped: &[QuotedWord], raw_seg: &str) -> Vec<String> {
    let mut bodies = Vec::new();
    if let Some(head) = unwrapped.first() {
        let base = exe_base_lower(&head.text);
        let is_shell_var = head.text.starts_with('$')
            && matches!(
                head.text.trim().to_ascii_lowercase().as_str(),
                "$shell" | "${shell}" | "$comspec" | "${comspec}" | "$0"
            );
        if base == "eval" && unwrapped.len() >= 2 {
            let joined = unwrapped
                .iter()
                .skip(1)
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" ");
            if !joined.trim().is_empty() {
                bodies.push(joined);
            }
        } else if is_shell_var
            || matches!(
                base.as_str(),
                "sh" | "bash" | "zsh" | "dash" | "pwsh" | "powershell" | "cmd"
            )
        {
            for (idx, w) in unwrapped.iter().enumerate().skip(1) {
                let low = w.text.to_ascii_lowercase();
                if matches!(
                    low.as_str(),
                    "-c" | "-lc" | "-ic" | "-xc" | "-ec" | "-command" | "/c" | "/k" | "/r"
                ) {
                    if let Some(script) = unwrapped.get(idx + 1)
                        && !script.text.trim().is_empty()
                    {
                        bodies.push(script.text.clone());
                    }
                    break;
                }
            }
        } else if base == "env" {
            for (idx, w) in unwrapped.iter().enumerate().skip(1) {
                if matches!(w.text.as_str(), "-S" | "--split-string")
                    && let Some(script) = unwrapped.get(idx + 1)
                {
                    bodies.push(script.text.clone());
                }
            }
        }
    }

    // Also extract command substitutions `$(...)` and backticks outside single quotes.
    let chars: Vec<char> = raw_seg.chars().collect();
    let mut in_single = false;
    let mut i = 0usize;
    while let Some(&c) = chars.get(i) {
        if c == '\\' && !in_single {
            i += 2;
            continue;
        }
        if c == '\'' {
            in_single = !in_single;
            i += 1;
            continue;
        }
        if !in_single && c == '$' && chars.get(i + 1) == Some(&'(') {
            let (mut depth, mut j, mut inner) = (1usize, i + 2, String::new());
            while let Some(&ch) = chars.get(j) {
                if ch == '(' {
                    depth += 1;
                } else if ch == ')' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                bodies.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        if !in_single && c == '`' {
            let (mut j, mut inner) = (i + 1, String::new());
            while let Some(&ch) = chars.get(j) {
                if ch == '`' {
                    break;
                }
                inner.push(ch);
                j += 1;
            }
            if !inner.trim().is_empty() {
                bodies.push(inner.trim().to_string());
            }
            i = j + 1;
            continue;
        }
        i += 1;
    }
    bodies
}

#[cfg(test)]
mod public_copy_path_tests {
    use super::is_public_copy_path;

    #[test]
    fn excludes_internal_scratch_and_meta_files_and_includes_public_docs() {
        assert!(is_public_copy_path("README.md"));
        assert!(is_public_copy_path("repo/docs/guide.md"));
        assert!(is_public_copy_path("repo/drafts/launch.txt"));
        assert!(is_public_copy_path("CHANGELOG.md"));
        assert!(!is_public_copy_path("src/main.rs"));
        assert!(!is_public_copy_path(
            "C:/Users/Sam/.gemini/antigravity/brain/abc/vestige_site_plan.md"
        ));
        assert!(!is_public_copy_path("repo/scratch/notes.md"));
        assert!(!is_public_copy_path("repo/AGENTS.md"));
        assert!(!is_public_copy_path("repo/HANDOFF.md"));
        assert!(!is_public_copy_path("repo/launch_plan.md"));
        assert!(!is_public_copy_path("repo/launch-plan.md"));
        assert!(!is_public_copy_path("C:/Users/Sam/.vestige/notes.md"));
        assert!(!is_public_copy_path("/tmp/draft.md"));
    }
}
