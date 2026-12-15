//! Cross-project pattern extraction and applicability matching.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

const MIN_PROJECTS_FOR_UNIVERSAL: usize = 2;
const MIN_SUCCESS_RATE: f64 = 0.6;

/// A universal pattern found across multiple projects.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UniversalPattern {
    pub id: String,
    pub pattern: CodePattern,
    pub projects_seen_in: Vec<String>,
    pub success_rate: f64,
    pub applicability: String,
    pub confidence: f64,
    pub first_seen: DateTime<Utc>,
    pub last_seen: DateTime<Utc>,
    pub application_count: u32,
}

/// A code pattern that can be learned and applied.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CodePattern {
    pub name: String,
    pub category: PatternCategory,
    pub description: String,
    pub example: Option<String>,
    pub triggers: Vec<PatternTrigger>,
    pub benefits: Vec<String>,
    pub considerations: Vec<String>,
}

/// Categories of patterns.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum PatternCategory {
    ErrorHandling,
    AsyncConcurrency,
    Testing,
    Architecture,
    Performance,
    Security,
    Debugging,
    Refactoring,
    Documentation,
    Tooling,
    Custom(String),
}

impl PatternCategory {
    /// Category whose canonical tag equals `tag` case-insensitively.
    pub fn from_tag(tag: &str) -> Option<Self> {
        let t = tag.trim().to_ascii_lowercase();
        [
            Self::ErrorHandling,
            Self::AsyncConcurrency,
            Self::Testing,
            Self::Architecture,
            Self::Performance,
            Self::Security,
            Self::Debugging,
            Self::Refactoring,
            Self::Documentation,
            Self::Tooling,
        ]
        .into_iter()
        .find(|c| category_to_string(c) == t)
    }
}

/// Condition that triggers pattern applicability.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatternTrigger {
    pub trigger_type: TriggerType,
    pub value: String,
    pub confidence: f64,
}

/// Types of triggers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TriggerType {
    FileName,
    CodeConstruct,
    ErrorMessage,
    DirectoryStructure,
    Dependency,
    Intent,
    Topic,
}

/// Knowledge applicable to current project context.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApplicableKnowledge {
    pub pattern: UniversalPattern,
    pub match_reason: String,
    pub applicability_confidence: f64,
    pub suggestions: Vec<String>,
    pub supporting_memories: Vec<String>,
}

/// A suggestion for applying patterns to a project.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Suggestion {
    pub suggestion: String,
    pub based_on: String,
    pub confidence: f64,
    pub evidence: Vec<String>,
    pub priority: u32,
}

/// Context about the current project.
#[derive(Debug, Clone, Default)]
pub struct ProjectContext {
    pub path: Option<PathBuf>,
    pub name: Option<String>,
    pub languages: Vec<String>,
    pub frameworks: Vec<String>,
    pub file_types: HashSet<String>,
    pub dependencies: Vec<String>,
    pub structure: Vec<String>,
}

impl ProjectContext {
    pub fn from_path(path: &Path) -> Self {
        Self {
            path: Some(path.to_path_buf()),
            name: path.file_name().map(|n| n.to_string_lossy().to_string()),
            ..Default::default()
        }
    }

    pub fn with_language(mut self, lang: &str) -> Self {
        self.languages.push(lang.to_string());
        self
    }

    pub fn with_framework(mut self, framework: &str) -> Self {
        self.frameworks.push(framework.to_string());
        self
    }
}

/// Memory input for cross-project learning.
#[derive(Debug, Clone)]
pub struct MemoryForLearning {
    pub id: String,
    pub content: String,
    pub project_name: String,
    pub category: Option<PatternCategory>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ProjectMemory {
    memory_id: String,
    project_name: String,
    category: Option<PatternCategory>,
    was_helpful: Option<bool>,
    timestamp: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct PatternOutcome {
    pattern_id: String,
    project_name: String,
    was_successful: bool,
    timestamp: DateTime<Utc>,
}

/// Cross-project learning engine.
pub struct CrossProjectLearner {
    patterns: Arc<RwLock<HashMap<String, UniversalPattern>>>,
    project_memories: Arc<RwLock<Vec<ProjectMemory>>>,
    outcomes: Arc<RwLock<Vec<PatternOutcome>>>,
}

impl Default for CrossProjectLearner {
    fn default() -> Self {
        Self::new()
    }
}

impl CrossProjectLearner {
    pub fn new() -> Self {
        Self {
            patterns: Arc::new(RwLock::new(HashMap::new())),
            project_memories: Arc::new(RwLock::new(Vec::new())),
            outcomes: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub fn find_universal_patterns(&self) -> Vec<UniversalPattern> {
        self.get_all_patterns()
            .into_iter()
            .filter(|p| {
                p.projects_seen_in.len() >= MIN_PROJECTS_FOR_UNIVERSAL
                    && p.success_rate >= MIN_SUCCESS_RATE
            })
            .collect()
    }

    pub fn apply_to_project(&self, project: &Path) -> Vec<Suggestion> {
        self.generate_suggestions(&ProjectContext::from_path(project))
    }

    pub fn apply_to_context(&self, context: &ProjectContext) -> Vec<Suggestion> {
        self.generate_suggestions(context)
    }

    pub fn detect_applicable(&self, context: &ProjectContext) -> Vec<ApplicableKnowledge> {
        let mut applicable: Vec<ApplicableKnowledge> = self
            .get_all_patterns()
            .into_iter()
            .filter_map(|p| Self::check_pattern_applicability(&p, context))
            .collect();
        applicable.sort_by(|a, b| {
            b.applicability_confidence
                .total_cmp(&a.applicability_confidence)
        });
        applicable
    }

    pub fn record_project_memory(
        &self,
        memory_id: &str,
        project_name: &str,
        category: Option<PatternCategory>,
    ) {
        if let Ok(mut memories) = self.project_memories.write() {
            memories.push(ProjectMemory {
                memory_id: memory_id.to_string(),
                project_name: project_name.to_string(),
                category,
                was_helpful: None,
                timestamp: Utc::now(),
            });
        }
    }

    pub fn record_pattern_outcome(
        &self,
        pattern_id: &str,
        project_name: &str,
        was_successful: bool,
    ) {
        if let Ok(mut outcomes) = self.outcomes.write() {
            outcomes.push(PatternOutcome {
                pattern_id: pattern_id.to_string(),
                project_name: project_name.to_string(),
                was_successful,
                timestamp: Utc::now(),
            });
        }
        self.update_pattern_success_rate(pattern_id);
    }

    pub fn add_pattern(&self, pattern: UniversalPattern) {
        if let Ok(mut patterns) = self.patterns.write() {
            patterns.insert(pattern.id.clone(), pattern);
        }
    }

    pub fn learn_from_memories(&self, memories: &[MemoryForLearning]) {
        let mut by_category: HashMap<PatternCategory, Vec<&MemoryForLearning>> = HashMap::new();
        for memory in memories {
            if let Some(cat) = &memory.category {
                by_category.entry(cat.clone()).or_default().push(memory);
            }
        }
        for (category, cat_memories) in by_category {
            self.extract_patterns_from_category(&category, &cat_memories);
        }
    }

    pub fn get_all_patterns(&self) -> Vec<UniversalPattern> {
        self.patterns
            .read()
            .map_or_else(|_| Vec::new(), |p| p.values().cloned().collect())
    }

    pub fn get_patterns_by_category(&self, category: &PatternCategory) -> Vec<UniversalPattern> {
        self.patterns.read().map_or_else(
            |_| Vec::new(),
            |p| {
                p.values()
                    .filter(|pat| &pat.pattern.category == category)
                    .cloned()
                    .collect()
            },
        )
    }

    fn generate_suggestions(&self, context: &ProjectContext) -> Vec<Suggestion> {
        let mut suggestions = Vec::new();
        for pattern in self.get_all_patterns() {
            if let Some(applicable) = Self::check_pattern_applicability(&pattern, context) {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "clamped to 0.0..=10.0 so conversion to u32 is exact"
                )]
                let base_priority =
                    (10.0 * applicable.applicability_confidence).clamp(0.0, 10.0) as u32;
                for (i, suggestion_text) in applicable.suggestions.iter().enumerate() {
                    suggestions.push(Suggestion {
                        suggestion: suggestion_text.clone(),
                        based_on: pattern.pattern.name.clone(),
                        confidence: applicable.applicability_confidence,
                        evidence: applicable.supporting_memories.clone(),
                        priority: base_priority
                            .saturating_sub(u32::try_from(i).unwrap_or(u32::MAX)),
                    });
                }
            }
        }
        suggestions.sort_by_key(|b| Reverse(b.priority));
        suggestions
    }

    fn check_pattern_applicability(
        pattern: &UniversalPattern,
        context: &ProjectContext,
    ) -> Option<ApplicableKnowledge> {
        let mut match_scores = Vec::new();
        let mut match_reasons = Vec::new();

        for trigger in &pattern.pattern.triggers {
            let (matches, reason) = Self::check_trigger(trigger, context);
            if matches {
                match_scores.push(trigger.confidence);
                match_reasons.push(reason);
            }
        }
        if match_scores.is_empty() {
            return None;
        }

        let count_f64 = f64::from(u32::try_from(match_scores.len()).unwrap_or(u32::MAX));
        let avg_confidence = match_scores.iter().sum::<f64>() / count_f64;
        let adjusted_confidence = avg_confidence * pattern.success_rate * pattern.confidence;
        if adjusted_confidence < 0.3 {
            return None;
        }

        let mut suggestions = vec![format!(
            "Consider using: {} - {}",
            pattern.pattern.name, pattern.pattern.description
        )];
        for benefit in &pattern.pattern.benefits {
            suggestions.push(format!("This can help with: {benefit}"));
        }
        if let Some(example) = &pattern.pattern.example {
            suggestions.push(format!("Example: {example}"));
        }

        Some(ApplicableKnowledge {
            pattern: pattern.clone(),
            match_reason: match_reasons.join("; "),
            applicability_confidence: adjusted_confidence,
            suggestions,
            supporting_memories: Vec::new(),
        })
    }

    fn check_trigger(trigger: &PatternTrigger, context: &ProjectContext) -> (bool, String) {
        match trigger.trigger_type {
            TriggerType::FileName => (
                context
                    .file_types
                    .iter()
                    .any(|ft| ft.contains(&trigger.value)),
                format!("Found {} files", trigger.value),
            ),
            TriggerType::Dependency => {
                let needle = trigger.value.to_lowercase();
                (
                    context
                        .dependencies
                        .iter()
                        .any(|d| d.to_lowercase().contains(&needle)),
                    format!("Uses {}", trigger.value),
                )
            }
            TriggerType::DirectoryStructure => (
                context.structure.iter().any(|d| d.contains(&trigger.value)),
                format!("Has {} directory", trigger.value),
            ),
            TriggerType::CodeConstruct
            | TriggerType::Topic
            | TriggerType::Intent
            | TriggerType::ErrorMessage => (false, String::new()),
        }
    }

    fn update_pattern_success_rate(&self, pattern_id: &str) {
        let (success_count, total_count) = {
            let Ok(outcomes) = self.outcomes.read() else {
                return;
            };
            let mut total = 0usize;
            let mut success = 0usize;
            for o in outcomes.iter().filter(|o| o.pattern_id == pattern_id) {
                total += 1;
                if o.was_successful {
                    success += 1;
                }
            }
            (success, total)
        };
        if total_count == 0 {
            return;
        }
        let success_rate = f64::from(u32::try_from(success_count).unwrap_or(u32::MAX))
            / f64::from(u32::try_from(total_count).unwrap_or(u32::MAX));
        if let Ok(mut patterns) = self.patterns.write()
            && let Some(pattern) = patterns.get_mut(pattern_id)
        {
            pattern.success_rate = success_rate;
            pattern.application_count = u32::try_from(total_count).unwrap_or(u32::MAX);
        }
    }

    fn extract_patterns_from_category(
        &self,
        category: &PatternCategory,
        memories: &[&MemoryForLearning],
    ) {
        let mut by_project: HashMap<&str, Vec<&MemoryForLearning>> = HashMap::new();
        for memory in memories {
            by_project
                .entry(&memory.project_name)
                .or_default()
                .push(memory);
        }
        if by_project.len() < MIN_PROJECTS_FOR_UNIVERSAL {
            return;
        }

        let mut keyword_projects: HashMap<String, HashSet<&str>> = HashMap::new();
        for (project, project_memories) in &by_project {
            for memory in project_memories {
                for word in memory.content.split_whitespace() {
                    let clean = word
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase();
                    if clean.len() > 5 {
                        keyword_projects.entry(clean).or_default().insert(project);
                    }
                }
            }
        }

        for (keyword, projects) in keyword_projects {
            if projects.len() >= MIN_PROJECTS_FOR_UNIVERSAL {
                let pattern_id = format!("auto-{}-{keyword}", category_to_string(category));
                if let Ok(mut patterns) = self.patterns.write()
                    && !patterns.contains_key(&pattern_id)
                {
                    let now = Utc::now();
                    patterns.insert(
                        pattern_id.clone(),
                        UniversalPattern {
                            id: pattern_id,
                            pattern: CodePattern {
                                name: format!("{keyword} pattern"),
                                category: category.clone(),
                                description: format!(
                                    "Pattern involving '{}' observed in {} projects",
                                    keyword,
                                    projects.len()
                                ),
                                example: None,
                                triggers: vec![PatternTrigger {
                                    trigger_type: TriggerType::Topic,
                                    value: keyword.clone(),
                                    confidence: 0.5,
                                }],
                                benefits: vec![],
                                considerations: vec![],
                            },
                            projects_seen_in: projects.iter().map(|s| (*s).to_string()).collect(),
                            success_rate: 0.5,
                            applicability: format!("When working with {keyword}"),
                            confidence: 0.5,
                            first_seen: now,
                            last_seen: now,
                            application_count: 0,
                        },
                    );
                }
            }
        }
    }
}

fn category_to_string(cat: &PatternCategory) -> &'static str {
    match cat {
        PatternCategory::ErrorHandling => "error-handling",
        PatternCategory::AsyncConcurrency => "async",
        PatternCategory::Testing => "testing",
        PatternCategory::Architecture => "architecture",
        PatternCategory::Performance => "performance",
        PatternCategory::Security => "security",
        PatternCategory::Debugging => "debugging",
        PatternCategory::Refactoring => "refactoring",
        PatternCategory::Documentation => "docs",
        PatternCategory::Tooling => "tooling",
        PatternCategory::Custom(_) => "custom",
    }
}
