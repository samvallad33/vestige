use std::path::Path;

use super::automaton::{AhoCorasick, extract_fenced_draft_blocks, normalize_for_scan};
use super::path_match::{
    added_lines_only, is_public_copy_path_in_cwd, path_matches_anchored_prefix,
};
use super::robdd;
use super::shell_match::{
    expand_all_command_segments, find_matching_shell_verb, matches_ast_command_pattern_expanded,
    matches_exact_command_segment_expanded,
};
use super::tools::{
    canonical_tool_family, is_cli_help_inspection, is_vestige_control_tool, tool_matches_spec,
};
use super::{
    CompiledPredicate, CompiledRule, CompiledRuleSet, RuleCompileError, RuleSurface, RuleViolation,
    extend_unique_violations, extract_shell_copy_payloads, make_violation,
    predicate_is_non_vacuous,
};

#[derive(Debug, Clone)]
pub(super) struct AcPatternEntry {
    pub(super) rule_idx: usize,
    pub(super) word_boundary: bool,
    pub(super) code_exempt: bool,
}

#[derive(Debug, Clone)]
pub struct RuleEngine {
    pub(super) rules: Vec<CompiledRule>,
    pub(super) guard_satisfiable: bool,
    has_bound_conflict: bool,
    compile_error: Option<String>,
    pub(super) ac_lower: AhoCorasick,
    pub(super) ac_lower_lens: Vec<usize>,
    pub(super) ac_lower_entries: Vec<AcPatternEntry>,
    pub(super) ac_exact: AhoCorasick,
    pub(super) ac_exact_lens: Vec<usize>,
    pub(super) ac_exact_entries: Vec<AcPatternEntry>,
    pub(super) punctuation_indices: Vec<usize>,
    pub(super) parenthetical_indices: Vec<usize>,
    command_indices: Vec<usize>,
    path_indices: Vec<usize>,
    pub(super) numeric_indices: Vec<usize>,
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
        let computed_sha = match super::store::canonical_rules_sha256(&set.rules) {
            Ok(h) => h,
            Err(err) => return Ok(std::sync::Arc::new(Self::new_with_error(set, err))),
        };
        if !set.rules.is_empty() && set.sha256.is_empty() {
            return Ok(std::sync::Arc::new(Self::new_with_error(
                set,
                "compiled rule set sha256 is empty".to_string(),
            )));
        }
        if !set.sha256.is_empty() && set.sha256 != computed_sha {
            return Ok(std::sync::Arc::new(Self::new_with_error(
                set,
                "compiled rule set sha256 does not match rules".to_string(),
            )));
        }
        let key = (computed_sha, set.rules.len());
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

    fn compile_error_violation(&self, surface: RuleSurface) -> Option<RuleViolation> {
        self.compile_error.as_ref().map(|err| RuleViolation {
            rule_id: "OP-RULES-CORRUPT".to_string(),
            source_memory_id: "rules-engine".to_string(),
            surface,
            summary: "Compiled rules failed to build; blocking fail-closed.".to_string(),
            matched_snippet: err.chars().take(180).collect(),
            remediation: "Inspect and rebuild compiled_rules.json before retrying.".to_string(),
        })
    }

    fn bound_conflict_violation(&self, surface: RuleSurface) -> Option<RuleViolation> {
        self.has_bound_conflict.then(|| RuleViolation {
            rule_id: "OP-RULES-CONFLICT".to_string(),
            source_memory_id: "rules-engine".to_string(),
            surface,
            summary: "Compiled rules contain contradictory numeric bounds; blocking fail-closed."
                .to_string(),
            matched_snippet: "floor > ceiling on identical scope and subject".to_string(),
            remediation: "Supersede or remove the conflicting numeric rule before retrying."
                .to_string(),
        })
    }

    pub fn evaluate_stop_message(&self, message: &str) -> Vec<RuleViolation> {
        if let Some(v) = self.compile_error_violation(RuleSurface::AllOutput) {
            return vec![v];
        }
        if let Some(v) = self.bound_conflict_violation(RuleSurface::AllOutput) {
            return vec![v];
        }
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
        if is_vestige_control_tool(tool_name) {
            return Vec::new();
        }
        if let Some(v) = self.compile_error_violation(RuleSurface::ToolShell) {
            return vec![v];
        }
        if let Some(v) = self.bound_conflict_violation(RuleSurface::ToolShell) {
            return vec![v];
        }
        if !self.guard_satisfiable || self.rules.is_empty() {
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
        if is_vestige_control_tool(tool_name) {
            return Vec::new();
        }
        if let Some(v) = self.compile_error_violation(RuleSurface::ToolShell) {
            return vec![v];
        }
        if let Some(v) = self.bound_conflict_violation(RuleSurface::ToolShell) {
            return vec![v];
        }
        if !self.guard_satisfiable
            || self.tool_order_indices.is_empty()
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
