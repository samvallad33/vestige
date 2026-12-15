//! Intent detection from recent user actions.

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

const MAX_ACTION_HISTORY: usize = 100;
const INTENT_WINDOW_MINUTES: i64 = 30;
const MIN_INTENT_CONFIDENCE: f64 = 0.4;

/// Detected intent from user actions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum DetectedIntent {
    Debugging {
        suspected_area: String,
        symptoms: Vec<String>,
    },
    Refactoring {
        target: String,
        goal: String,
    },
    NewFeature {
        feature_description: String,
        related_components: Vec<String>,
    },
    Learning {
        topic: String,
        level: LearningLevel,
    },
    Maintenance {
        maintenance_type: MaintenanceType,
        target: Option<String>,
    },
    CodeReview {
        files: Vec<String>,
        depth: ReviewDepth,
    },
    Documentation {
        subject: String,
    },
    Optimization {
        target: String,
        optimization_type: OptimizationType,
    },
    Integration {
        system: String,
    },
    Unknown,
}

impl DetectedIntent {
    pub fn description(&self) -> String {
        match self {
            Self::Debugging { suspected_area, .. } => {
                format!("Debugging issue in {suspected_area}")
            }
            Self::Refactoring { target, goal } => format!("Refactoring {target} to {goal}"),
            Self::NewFeature {
                feature_description,
                ..
            } => format!("Building: {feature_description}"),
            Self::Learning { topic, .. } => format!("Learning about {topic}"),
            Self::Maintenance {
                maintenance_type, ..
            } => format!("{maintenance_type:?} maintenance"),
            Self::CodeReview { files, .. } => format!("Reviewing {} files", files.len()),
            Self::Documentation { subject } => format!("Documenting {subject}"),
            Self::Optimization { target, .. } => format!("Optimizing {target}"),
            Self::Integration { system } => format!("Integrating with {system}"),
            Self::Unknown => "Unknown intent".to_string(),
        }
    }

    pub fn relevant_tags(&self) -> Vec<String> {
        let named: Vec<&str> = match self {
            Self::Debugging { suspected_area, .. } => vec![suspected_area.as_str()],
            Self::Refactoring { target, .. } | Self::Optimization { target, .. } => {
                vec![target.as_str()]
            }
            Self::NewFeature {
                feature_description,
                ..
            } => vec![feature_description.as_str()],
            Self::Learning { topic, .. } => vec![topic.as_str()],
            Self::Maintenance { target, .. } => target.iter().map(String::as_str).collect(),
            Self::CodeReview { files, .. } => files.iter().map(String::as_str).collect(),
            Self::Documentation { subject } => vec![subject.as_str()],
            Self::Integration { system } => vec![system.as_str()],
            Self::Unknown => vec![],
        };
        named
            .into_iter()
            .filter(|t| !t.is_empty())
            .map(str::to_lowercase)
            .collect()
    }
}

/// Maintenance activity classification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MaintenanceType {
    DependencyUpdate,
    SecurityPatch,
    Cleanup,
    Configuration,
    Migration,
}

/// Estimated learning depth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum LearningLevel {
    Beginner,
    Intermediate,
    Advanced,
}

/// Depth of code review.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum ReviewDepth {
    Shallow,
    Standard,
    Deep,
}

/// Optimization target dimension.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum OptimizationType {
    Speed,
    Memory,
    Size,
    Startup,
}

/// A recorded user action indicating intent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UserAction {
    pub action_type: ActionType,
    pub file: Option<PathBuf>,
    pub content: Option<String>,
    pub timestamp: DateTime<Utc>,
    pub metadata: HashMap<String, String>,
}

impl UserAction {
    fn build(action_type: ActionType, file: Option<PathBuf>, content: Option<String>) -> Self {
        Self {
            action_type,
            file,
            content,
            timestamp: Utc::now(),
            metadata: HashMap::new(),
        }
    }

    pub fn file_opened(path: &str) -> Self {
        Self::build(ActionType::FileOpened, Some(PathBuf::from(path)), None)
    }

    pub fn file_edited(path: &str) -> Self {
        Self::build(ActionType::FileEdited, Some(PathBuf::from(path)), None)
    }

    pub fn search(query: &str) -> Self {
        Self::build(ActionType::Search, None, Some(query.to_string()))
    }

    pub fn error(message: &str) -> Self {
        Self::build(
            ActionType::ErrorEncountered,
            None,
            Some(message.to_string()),
        )
    }

    pub fn command(cmd: &str) -> Self {
        Self::build(ActionType::CommandExecuted, None, Some(cmd.to_string()))
    }

    pub fn docs_viewed(topic: &str) -> Self {
        Self::build(
            ActionType::DocumentationViewed,
            None,
            Some(topic.to_string()),
        )
    }

    pub fn with_metadata(mut self, key: &str, value: &str) -> Self {
        self.metadata.insert(key.to_string(), value.to_string());
        self
    }
}

/// Types of user actions.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum ActionType {
    FileOpened,
    FileEdited,
    FileCreated,
    FileDeleted,
    Search,
    CommandExecuted,
    ErrorEncountered,
    DocumentationViewed,
    TestsRun,
    DebugStarted,
    GitCommit,
    DiffViewed,
}

/// Result of intent detection with confidence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IntentDetectionResult {
    pub primary_intent: DetectedIntent,
    pub confidence: f64,
    pub alternatives: Vec<(DetectedIntent, f64)>,
    pub evidence: Vec<String>,
    pub detected_at: DateTime<Utc>,
}

/// Intent detector that analyzes user actions.
pub struct IntentDetector {
    actions: Arc<RwLock<VecDeque<UserAction>>>,
    patterns: Vec<IntentPattern>,
}

#[allow(
    clippy::type_complexity,
    reason = "internal scorer callback type stored inside IntentPattern registry"
)]
struct IntentPattern {
    scorer: Box<dyn Fn(&[&UserAction]) -> (DetectedIntent, f64) + Send + Sync>,
}

impl Default for IntentDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl IntentDetector {
    pub fn new() -> Self {
        Self {
            actions: Arc::new(RwLock::new(VecDeque::with_capacity(MAX_ACTION_HISTORY))),
            patterns: Self::build_patterns(),
        }
    }

    pub fn record_action(&self, action: UserAction) {
        if let Ok(mut actions) = self.actions.write() {
            actions.push_back(action);
            while actions.len() > MAX_ACTION_HISTORY {
                actions.pop_front();
            }
        }
    }

    pub fn detect_intent(&self) -> IntentDetectionResult {
        let actions = self.get_recent_actions();
        if actions.is_empty() {
            return IntentDetectionResult {
                primary_intent: DetectedIntent::Unknown,
                confidence: 0.0,
                alternatives: vec![],
                evidence: vec![],
                detected_at: Utc::now(),
            };
        }

        let action_refs: Vec<_> = actions.iter().collect();
        let mut scores: Vec<(DetectedIntent, f64)> = self
            .patterns
            .iter()
            .map(|p| (p.scorer)(&action_refs))
            .filter(|(_, score)| *score >= MIN_INTENT_CONFIDENCE)
            .collect();

        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let evidence = Self::collect_evidence(&actions);

        let mut iter = scores.into_iter();
        let Some((primary_intent, confidence)) = iter.next() else {
            return IntentDetectionResult {
                primary_intent: DetectedIntent::Unknown,
                confidence: 0.0,
                alternatives: vec![],
                evidence,
                detected_at: Utc::now(),
            };
        };

        IntentDetectionResult {
            primary_intent,
            confidence,
            alternatives: iter.take(3).collect(),
            evidence,
            detected_at: Utc::now(),
        }
    }

    pub fn memories_for_intent(&self, intent: &DetectedIntent) -> IntentMemoryQuery {
        IntentMemoryQuery {
            tags: intent.relevant_tags(),
            keywords: Self::extract_intent_keywords(intent),
            recency_boost: matches!(intent, DetectedIntent::Debugging { .. }),
        }
    }

    pub fn clear_actions(&self) {
        if let Ok(mut actions) = self.actions.write() {
            actions.clear();
        }
    }

    pub fn action_count(&self) -> usize {
        self.actions.read().map_or(0, |a| a.len())
    }

    fn get_recent_actions(&self) -> Vec<UserAction> {
        let cutoff = Utc::now() - Duration::minutes(INTENT_WINDOW_MINUTES);
        self.actions.read().map_or_else(
            |_| Vec::new(),
            |actions| {
                actions
                    .iter()
                    .filter(|a| a.timestamp > cutoff)
                    .cloned()
                    .collect()
            },
        )
    }

    fn build_patterns() -> Vec<IntentPattern> {
        vec![
            IntentPattern {
                scorer: Box::new(|actions| {
                    let mut score: f64 = 0.0;
                    let mut symptoms = Vec::new();
                    let mut suspected_area = String::new();
                    for action in actions {
                        match action.action_type {
                            ActionType::ErrorEncountered => {
                                score += 0.3;
                                if let Some(content) = &action.content {
                                    symptoms.push(content.clone());
                                }
                            }
                            ActionType::DebugStarted => score += 0.4,
                            ActionType::FileOpened | ActionType::FileEdited => {
                                if let Some(name) = action.file.as_ref().and_then(|f| f.file_name())
                                {
                                    suspected_area = name.to_string_lossy().to_string();
                                }
                            }
                            _ => {}
                        }
                    }
                    let suspected_area = if suspected_area.is_empty() {
                        "unknown".to_string()
                    } else {
                        suspected_area
                    };
                    (
                        DetectedIntent::Debugging {
                            suspected_area,
                            symptoms,
                        },
                        score.min(1.0),
                    )
                }),
            },
            IntentPattern {
                scorer: Box::new(|actions| {
                    let mut edit_count = 0usize;
                    let mut target = String::new();
                    for action in actions
                        .iter()
                        .filter(|a| a.action_type == ActionType::FileEdited)
                    {
                        edit_count += 1;
                        if let Some(file) = &action.file {
                            target = file.to_string_lossy().to_string();
                        }
                    }
                    let score = if edit_count >= 3 { 0.3 } else { 0.0 };
                    let target = if target.is_empty() {
                        "code".to_string()
                    } else {
                        target
                    };
                    (
                        DetectedIntent::Refactoring {
                            target,
                            goal: "improve structure".to_string(),
                        },
                        score,
                    )
                }),
            },
            IntentPattern {
                scorer: Box::new(|actions| {
                    let mut score: f64 = 0.0;
                    let mut topic = String::new();
                    for action in actions
                        .iter()
                        .filter(|a| a.action_type == ActionType::DocumentationViewed)
                    {
                        score += 0.3;
                        if let Some(content) = &action.content {
                            topic.clone_from(content);
                        }
                    }
                    let topic = if topic.is_empty() {
                        "unknown".to_string()
                    } else {
                        topic
                    };
                    (
                        DetectedIntent::Learning {
                            topic,
                            level: LearningLevel::Intermediate,
                        },
                        score.min(1.0),
                    )
                }),
            },
            IntentPattern {
                scorer: Box::new(|actions| {
                    let mut created = false;
                    let mut description = String::new();
                    let mut related_components = Vec::new();
                    for action in actions {
                        match action.action_type {
                            ActionType::FileCreated => {
                                created = true;
                                if let Some(file) = &action.file {
                                    description = file.file_name().map_or_else(String::new, |n| {
                                        n.to_string_lossy().to_string()
                                    });
                                }
                            }
                            ActionType::FileOpened | ActionType::FileEdited => {
                                if let Some(file) = &action.file {
                                    related_components.push(file.to_string_lossy().to_string());
                                }
                            }
                            _ => {}
                        }
                    }
                    let feature_description = if description.is_empty() {
                        "new feature".to_string()
                    } else {
                        description
                    };
                    (
                        DetectedIntent::NewFeature {
                            feature_description,
                            related_components,
                        },
                        if created { 0.4 } else { 0.0 },
                    )
                }),
            },
        ]
    }

    fn collect_evidence(actions: &[UserAction]) -> Vec<String> {
        actions
            .iter()
            .take(5)
            .map(|a| match a.action_type {
                ActionType::FileOpened | ActionType::FileEdited => format!(
                    "{:?}: {}",
                    a.action_type,
                    a.file
                        .as_ref()
                        .map_or_else(String::new, |f| f.to_string_lossy().to_string())
                ),
                ActionType::Search => format!("Searched: {}", a.content.as_deref().unwrap_or("")),
                ActionType::ErrorEncountered => {
                    format!("Error: {}", a.content.as_deref().unwrap_or(""))
                }
                _ => format!("{:?}", a.action_type),
            })
            .collect()
    }

    fn extract_intent_keywords(intent: &DetectedIntent) -> Vec<String> {
        match intent {
            DetectedIntent::Debugging {
                suspected_area,
                symptoms,
            } => {
                let mut kw = vec![suspected_area.clone()];
                kw.extend(symptoms.iter().take(3).cloned());
                kw
            }
            DetectedIntent::Refactoring { target, goal } => vec![target.clone(), goal.clone()],
            DetectedIntent::NewFeature {
                feature_description,
                related_components,
            } => {
                let mut kw = vec![feature_description.clone()];
                kw.extend(related_components.iter().take(3).cloned());
                kw
            }
            DetectedIntent::Learning { topic, .. } => vec![topic.clone()],
            DetectedIntent::Integration { system } => vec![system.clone()],
            _ => vec![],
        }
    }
}

/// Query parameters for finding memories relevant to an intent.
#[derive(Debug, Clone)]
pub struct IntentMemoryQuery {
    pub tags: Vec<String>,
    pub keywords: Vec<String>,
    pub recency_boost: bool,
}
