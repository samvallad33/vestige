//! Deterministic `O(1)` Strata rule compiler and single-pass Aho-Corasick enforcement
//! kernel shared between `vestige-hook` and `vestige-mcp`.

pub mod automaton;
pub mod compiler;
mod engine;
mod engine_text;
pub mod mission;
pub mod offline;
mod path_match;
pub mod payloads;
pub mod prose;
mod registry;
pub mod robdd;
mod shell_match;
pub mod store;
mod tools;
pub mod waivers;

use serde::{Deserialize, Serialize};

pub use compiler::{compile_memory_to_rules, is_imperative_directive_prompt};
pub use engine::RuleEngine;
pub use offline::{
    OfflineRuleContextItem, load_offline_rules_context, offline_rule_matches_cwd,
    render_authoritative_rules_block, rules_context_path, write_offline_rules_context_with_key,
};
#[cfg(test)]
use path_match::is_public_copy_path;
pub(crate) use path_match::is_public_copy_path_in_cwd;
pub use payloads::extract_shell_copy_payloads;
pub use prose::{validate_rule_lines, validate_rule_lines_with_authority};
pub use registry::{UnreadableRegistry, try_discover_registered_store_dirs};
pub use store::{
    RULES_SCHEMA_VERSION, RuleStoreError, bootstrap_snapshot, bootstrap_snapshot_preserving_live,
    has_rules_state, load_merged_snapshot, load_snapshot, platform_default_data_dir,
    preserve_corrupt_snapshot_copy, remove_memory_rules, rules_snapshot_path, save_snapshot_atomic,
    try_load_last_good_snapshot, try_load_merged_snapshot, try_load_merged_snapshot_with,
    try_load_snapshot, upsert_memory_rules,
};

pub use tools::{
    is_known_host_tool, is_reader_tool, is_shell_tool_name, unknown_tool_paths, unknown_tool_script,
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

    pub(super) const fn bdd_var_index(self) -> u16 {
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

pub(super) fn make_violation(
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

pub(super) fn extend_unique_violations(dst: &mut Vec<RuleViolation>, extra: Vec<RuleViolation>) {
    for v in extra {
        if !dst.iter().any(|e| e.rule_id == v.rule_id) {
            dst.push(v);
        }
    }
}

pub(super) fn predicate_is_non_vacuous(pred: &CompiledPredicate) -> bool {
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RuleCompileError(pub robdd::BddError);

impl std::fmt::Display for RuleCompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OP-RULES-CORRUPT compile error: {}", self.0)
    }
}

impl std::error::Error for RuleCompileError {}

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
