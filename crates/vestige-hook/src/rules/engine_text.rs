use super::automaton::{
    check_numeric_bound, extract_prose_segments, find_parenthetical_prose, is_word_boundary,
    normalize_for_scan,
};
use super::engine::RuleEngine;
use super::tools::exact_slice_for_lower_span;
use super::{CompiledPredicate, RuleSurface, RuleViolation, make_violation};

impl RuleEngine {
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
                                " (supersede via fossilize if retired).",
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
}
