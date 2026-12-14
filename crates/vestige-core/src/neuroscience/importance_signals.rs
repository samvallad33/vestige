//! Multi-channel importance signaling (novelty, arousal, reward, attention).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

const DEFAULT_NOVELTY_WEIGHT: f64 = 0.25;
const DEFAULT_AROUSAL_WEIGHT: f64 = 0.30;
const DEFAULT_REWARD_WEIGHT: f64 = 0.25;
const DEFAULT_ATTENTION_WEIGHT: f64 = 0.20;
const MIN_IMPORTANCE: f64 = 0.05;
const MAX_IMPORTANCE: f64 = 1.0;
const DEFAULT_NOVELTY_THRESHOLD: f64 = 0.3;
const MAX_PREDICTION_PATTERNS: usize = 10_000;
const PATTERN_DECAY_RATE: f64 = 0.99;
const MAX_OUTCOME_HISTORY: usize = 5_000;
const LEARNING_MODE_TIMEOUT_MINUTES: i64 = 30;

// hardcode-scan: closed-class (English negation words)
const NEGATIONS: &[&str] = &[
    "not",
    "no",
    "never",
    "neither",
    "nobody",
    "nothing",
    "nowhere",
    "dont",
    "doesn't",
    "didn't",
    "won't",
    "wouldn't",
    "couldn't",
    "shouldn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "cannot",
    "can't",
];

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Environmental context for importance computation.
#[derive(Debug, Clone, Default)]
pub struct Context {
    pub session_id: Option<String>,
    pub project: Option<String>,
    pub recent_queries: Vec<String>,
    pub timestamp: Option<DateTime<Utc>>,
    pub learning_session_active: bool,
    pub emotional_context: Option<String>,
    pub context_tags: Vec<String>,
    pub recent_memory_ids: Vec<String>,
}

impl Context {
    pub fn current() -> Self {
        Self {
            timestamp: Some(Utc::now()),
            ..Default::default()
        }
    }

    pub fn with_session(mut self, session_id: impl Into<String>) -> Self {
        self.session_id = Some(session_id.into());
        self
    }

    pub fn with_project(mut self, project: impl Into<String>) -> Self {
        self.project = Some(project.into());
        self
    }

    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.recent_queries.push(query.into());
        self
    }

    pub fn with_learning_session(mut self, active: bool) -> Self {
        self.learning_session_active = active;
        self
    }

    pub fn with_emotional_context(mut self, context: impl Into<String>) -> Self {
        self.emotional_context = Some(context.into());
        self
    }

    pub fn with_tags(mut self, tags: Vec<String>) -> Self {
        self.context_tags = tags;
        self
    }
}

/// Prediction-error novelty signal.
#[derive(Debug)]
pub struct NoveltySignal {
    prediction_model: PredictionModel,
    novelty_threshold: f64,
}

impl Default for NoveltySignal {
    fn default() -> Self {
        Self::new()
    }
}

impl NoveltySignal {
    pub fn new() -> Self {
        Self {
            prediction_model: PredictionModel::new(),
            novelty_threshold: DEFAULT_NOVELTY_THRESHOLD,
        }
    }

    pub fn with_threshold(mut self, threshold: f64) -> Self {
        self.novelty_threshold = threshold.clamp(0.0, 1.0);
        self
    }

    pub fn compute(&self, content: &str, context: &Context) -> f64 {
        let prediction_error = self.prediction_model.compute_prediction_error(content);
        let context_modifier = Self::compute_context_modifier(content, context);
        let raw_novelty = (prediction_error * 0.7) + (context_modifier * 0.3);
        let adjusted = if raw_novelty < self.novelty_threshold {
            raw_novelty * 0.5
        } else {
            raw_novelty
        };
        adjusted.clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub fn update_model(&mut self, content: &str) {
        self.prediction_model.learn(content);
    }

    pub fn is_novel(&self, content: &str, context: &Context) -> bool {
        self.compute(content, context) > self.novelty_threshold
    }

    pub fn explain(&self, content: &str, context: &Context) -> NoveltyExplanation {
        NoveltyExplanation {
            score: self.compute(content, context),
            novel_patterns: self.prediction_model.find_novel_patterns(content),
            familiar_patterns: self.prediction_model.find_familiar_patterns(content),
            prediction_confidence: self.prediction_model.pattern_coverage(content),
        }
    }

    fn compute_context_modifier(content: &str, context: &Context) -> f64 {
        let mut modifier: f64 = 0.5;
        if !context.recent_queries.is_empty() {
            let content_lower = content.to_lowercase();
            let has_overlap = context
                .recent_queries
                .iter()
                .any(|q| content_lower.contains(&q.to_lowercase()));
            if !has_overlap {
                modifier += 0.3;
            }
        }
        if context.project.is_some() {
            modifier += 0.1;
        }
        modifier.clamp(0.0, 1.0)
    }
}

/// Transparency breakdown of novelty scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoveltyExplanation {
    pub score: f64,
    pub novel_patterns: Vec<String>,
    pub familiar_patterns: Vec<String>,
    pub prediction_confidence: f64,
}

impl NoveltyExplanation {
    pub fn explain(&self) -> String {
        if self.score > 0.7 {
            let preview = self
                .novel_patterns
                .iter()
                .take(3)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ");
            format!(
                "Highly novel content ({:.0}% new). Novel patterns: {preview}",
                self.score * 100.0
            )
        } else if self.score > 0.4 {
            format!(
                "Moderately novel ({:.0}% new). Mix of familiar and new patterns.",
                self.score * 100.0
            )
        } else {
            format!(
                "Familiar content ({:.0}% expected). Matches known patterns.",
                (1.0 - self.score) * 100.0
            )
        }
    }
}

#[derive(Debug)]
struct PredictionModel {
    patterns: Arc<RwLock<HashMap<String, u32>>>,
    total_count: Arc<RwLock<u64>>,
    ngram_size: usize,
}

impl PredictionModel {
    fn new() -> Self {
        Self {
            patterns: Arc::new(RwLock::new(HashMap::new())),
            total_count: Arc::new(RwLock::new(0)),
            ngram_size: 3,
        }
    }

    fn learn(&self, content: &str) {
        let ngrams = self.extract_ngrams(content);
        if let Ok(mut patterns) = self.patterns.write()
            && let Ok(mut total) = self.total_count.write()
        {
            for ngram in ngrams {
                *patterns.entry(ngram).or_insert(0) += 1;
                *total += 1;
            }
            if patterns.len() > MAX_PREDICTION_PATTERNS {
                Self::apply_decay(&mut patterns);
                *total = patterns.values().map(|&c| u64::from(c)).sum();
            }
        }
    }

    fn compute_prediction_error(&self, content: &str) -> f64 {
        let ngrams = self.extract_ngrams(content);
        if ngrams.is_empty() {
            return 0.5;
        }
        let Ok(patterns) = self.patterns.read() else {
            return 0.5;
        };
        let Ok(total) = self.total_count.read().map(|t| *t) else {
            return 0.5;
        };
        if total == 0 || patterns.is_empty() {
            return 1.0;
        }

        let mut unexpected_count = 0usize;
        let mut total_surprise = 0.0;
        let total_f = f64::from(u32::try_from(total).unwrap_or(u32::MAX));
        for ngram in &ngrams {
            if let Some(&count) = patterns.get(ngram) {
                total_surprise += 1.0 - (f64::from(count) / total_f).sqrt();
            } else {
                unexpected_count += 1;
                total_surprise += 1.0;
            }
        }
        let ngrams_f = usize_to_f64(ngrams.len());
        let unexpected_ratio = usize_to_f64(unexpected_count) / ngrams_f;
        let avg_surprise = total_surprise / ngrams_f;
        (unexpected_ratio * 0.6 + avg_surprise * 0.4).clamp(0.0, 1.0)
    }

    fn pattern_coverage(&self, content: &str) -> f64 {
        let ngrams = self.extract_ngrams(content);
        if ngrams.is_empty() {
            return 0.0;
        }
        let Ok(patterns) = self.patterns.read() else {
            return 0.0;
        };
        let known = ngrams
            .iter()
            .filter(|ng| patterns.contains_key(*ng))
            .count();
        usize_to_f64(known) / usize_to_f64(ngrams.len())
    }

    fn find_novel_patterns(&self, content: &str) -> Vec<String> {
        let ngrams = self.extract_ngrams(content);
        let Ok(patterns) = self.patterns.read() else {
            return Vec::new();
        };
        ngrams
            .into_iter()
            .filter(|ng| !patterns.contains_key(ng))
            .take(5)
            .collect()
    }

    fn find_familiar_patterns(&self, content: &str) -> Vec<String> {
        let ngrams = self.extract_ngrams(content);
        let Ok(patterns) = self.patterns.read() else {
            return Vec::new();
        };
        let mut familiar: Vec<_> = ngrams
            .into_iter()
            .filter_map(|ng| patterns.get(&ng).map(|&count| (ng, count)))
            .collect();
        familiar.sort_by_key(|b| std::cmp::Reverse(b.1));
        familiar.into_iter().take(5).map(|(ng, _)| ng).collect()
    }

    fn extract_ngrams(&self, content: &str) -> Vec<String> {
        let lowercased = content.to_lowercase();
        let words: Vec<&str> = lowercased
            .split_whitespace()
            .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() < self.ngram_size {
            return words.into_iter().map(str::to_string).collect();
        }
        words
            .windows(self.ngram_size)
            .map(|w| w.join(" "))
            .collect()
    }

    fn apply_decay(patterns: &mut HashMap<String, u32>) {
        let mut entries: Vec<_> = patterns.iter().map(|(k, &v)| (k.clone(), v)).collect();
        entries.sort_by_key(|a| a.1);
        let remove_count = patterns.len() / 5;
        for (key, _) in entries.into_iter().take(remove_count) {
            patterns.remove(&key);
        }
        for count in patterns.values_mut() {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "f64::from(u32) * PATTERN_DECAY_RATE (0.0..=1.0) stays in 0..=u32::MAX"
            )]
            let decayed = (f64::from(*count) * PATTERN_DECAY_RATE).max(0.0) as u32;
            *count = decayed;
        }
    }
}

/// Emotional intensity arousal signal.
#[derive(Debug)]
pub struct ArousalSignal {
    sentiment_analyzer: SentimentAnalyzer,
    intensity_keywords: HashSet<String>,
}

impl Default for ArousalSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl ArousalSignal {
    pub fn new() -> Self {
        Self {
            sentiment_analyzer: SentimentAnalyzer::new(),
            intensity_keywords: HashSet::new(),
        }
    }

    pub fn with_keywords(mut self, keywords: impl IntoIterator<Item = impl Into<String>>) -> Self {
        for kw in keywords {
            self.intensity_keywords.insert(kw.into().to_lowercase());
        }
        self
    }

    pub fn compute(&self, content: &str) -> f64 {
        let sentiment = self.sentiment_analyzer.analyze(content);
        let raw_arousal = sentiment.magnitude * 0.35
            + self.compute_keyword_intensity(content) * 0.30
            + Self::compute_punctuation_intensity(content) * 0.20
            + Self::compute_capitalization_intensity(content) * 0.15;
        raw_arousal.clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub fn detect_emotional_markers(&self, content: &str) -> Vec<EmotionalMarker> {
        let mut markers = Vec::new();
        let content_lower = content.to_lowercase();
        for keyword in &self.intensity_keywords {
            if content_lower.contains(keyword) {
                markers.push(EmotionalMarker {
                    marker_type: MarkerType::IntensityKeyword,
                    text: keyword.clone(),
                    intensity: 0.8,
                });
            }
        }
        let sentiment = self.sentiment_analyzer.analyze(content);
        let sentiment_type = if sentiment.polarity >= 0.0 {
            MarkerType::PositiveSentiment
        } else {
            MarkerType::NegativeSentiment
        };
        for word in sentiment.contributing_words {
            markers.push(EmotionalMarker {
                marker_type: sentiment_type.clone(),
                text: word,
                intensity: sentiment.magnitude.abs(),
            });
        }
        if content.contains("!!!") || content.contains("???") {
            markers.push(EmotionalMarker {
                marker_type: MarkerType::PunctuationEmphasis,
                text: "Multiple punctuation".to_string(),
                intensity: 0.7,
            });
        }
        let caps_ratio = Self::compute_capitalization_intensity(content);
        if caps_ratio > 0.3 {
            markers.push(EmotionalMarker {
                marker_type: MarkerType::Capitalization,
                text: "Excessive capitalization".to_string(),
                intensity: caps_ratio,
            });
        }
        markers
    }

    pub fn explain(&self, content: &str) -> ArousalExplanation {
        let sentiment = self.sentiment_analyzer.analyze(content);
        ArousalExplanation {
            score: self.compute(content),
            emotional_markers: self.detect_emotional_markers(content),
            sentiment_polarity: sentiment.polarity,
            sentiment_magnitude: sentiment.magnitude,
        }
    }

    fn compute_keyword_intensity(&self, content: &str) -> f64 {
        let content_lower = content.to_lowercase();
        let word_count = usize_to_f64(content.split_whitespace().count().max(1));
        let keyword_count = usize_to_f64(
            self.intensity_keywords
                .iter()
                .filter(|kw| content_lower.contains(kw.as_str()))
                .count(),
        );
        (keyword_count / word_count * 10.0).min(1.0)
    }

    fn compute_punctuation_intensity(content: &str) -> f64 {
        let char_count = usize_to_f64(content.chars().count().max(1));
        let excl = usize_to_f64(content.matches('!').count());
        let quest = usize_to_f64(content.matches('?').count());
        let multi = (usize_to_f64(content.matches("!!").count())
            + usize_to_f64(content.matches("??").count()))
            * 2.0;
        ((excl + quest + multi) / char_count * 20.0).min(1.0)
    }

    fn compute_capitalization_intensity(content: &str) -> f64 {
        let mut total_alpha = 0usize;
        let mut upper = 0usize;
        for c in content.chars().filter(|c| c.is_alphabetic()) {
            total_alpha += 1;
            if c.is_uppercase() {
                upper += 1;
            }
        }
        if total_alpha == 0 {
            return 0.0;
        }
        let ratio = usize_to_f64(upper) / usize_to_f64(total_alpha);
        if ratio > 0.3 {
            ((ratio - 0.3) * 2.0).min(1.0)
        } else {
            0.0
        }
    }
}

/// Emotional marker detected in content.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmotionalMarker {
    pub marker_type: MarkerType,
    pub text: String,
    pub intensity: f64,
}

/// Categories of emotional markers.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum MarkerType {
    PositiveSentiment,
    NegativeSentiment,
    IntensityKeyword,
    PunctuationEmphasis,
    Capitalization,
}

/// Transparency breakdown of arousal scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArousalExplanation {
    pub score: f64,
    pub emotional_markers: Vec<EmotionalMarker>,
    pub sentiment_polarity: f64,
    pub sentiment_magnitude: f64,
}

impl ArousalExplanation {
    pub fn explain(&self) -> String {
        let level = if self.score > 0.7 {
            "Highly emotional"
        } else if self.score > 0.4 {
            "Moderately emotional"
        } else {
            "Emotionally neutral"
        };
        let sentiment = if self.sentiment_polarity > 0.3 {
            "positive"
        } else if self.sentiment_polarity < -0.3 {
            "negative"
        } else {
            "neutral"
        };
        format!(
            "{level} content ({:.0}% arousal) with {sentiment} sentiment. {} markers detected.",
            self.score * 100.0,
            self.emotional_markers.len()
        )
    }
}

/// Keyword-based sentiment analyzer (ships with empty open-class lexicons by default).
#[derive(Debug)]
#[allow(
    clippy::struct_field_names,
    reason = "distinct positive/negative/negation sentiment word collections"
)]
pub struct SentimentAnalyzer {
    positive_words: HashMap<String, f64>,
    negative_words: HashMap<String, f64>,
    negation_words: HashSet<String>,
}

impl Default for SentimentAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

impl SentimentAnalyzer {
    pub fn new() -> Self {
        Self {
            positive_words: HashMap::new(),
            negative_words: HashMap::new(),
            negation_words: NEGATIONS.iter().copied().map(str::to_string).collect(),
        }
    }

    pub fn analyze(&self, content: &str) -> SentimentResult {
        let lowercased = content.to_lowercase();
        let words: Vec<&str> = lowercased
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();

        let (mut pos, mut neg) = (0.0, 0.0);
        let mut contributing_words = Vec::new();
        let mut negated = false;

        for (i, &word) in words.iter().enumerate() {
            if self.negation_words.contains(word) {
                negated = true;
                continue;
            }
            if let Some(&weight) = self.positive_words.get(word) {
                if negated {
                    neg += weight;
                    negated = false;
                } else {
                    pos += weight;
                }
                contributing_words.push(word.to_string());
            }
            if let Some(&weight) = self.negative_words.get(word) {
                if negated {
                    pos += weight;
                    negated = false;
                } else {
                    neg += weight;
                }
                contributing_words.push(word.to_string());
            }
            if i > 0 && negated {
                negated = false;
            }
        }

        let word_count = usize_to_f64(words.len().max(1));
        let total = pos + neg;
        SentimentResult {
            polarity: if total > 0.0 {
                (pos - neg) / total
            } else {
                0.0
            },
            magnitude: (total / word_count * 5.0).min(1.0),
            contributing_words,
        }
    }
}

/// Result of sentiment analysis.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SentimentResult {
    pub polarity: f64,
    pub magnitude: f64,
    pub contributing_words: Vec<String>,
}

/// Reinforcement-learning reward signal tracking memory outcome history.
#[derive(Debug)]
pub struct RewardSignal {
    outcome_history: Arc<RwLock<HashMap<String, Outcome>>>,
    reward_patterns: Arc<RwLock<Vec<RewardPattern>>>,
}

impl Default for RewardSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl RewardSignal {
    pub fn new() -> Self {
        Self {
            outcome_history: Arc::new(RwLock::new(HashMap::new())),
            reward_patterns: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub fn record_outcome(&self, memory_id: &str, outcome_type: OutcomeType) {
        if let Ok(mut history) = self.outcome_history.write() {
            history
                .entry(memory_id.to_string())
                .or_insert_with(|| Outcome::new(memory_id))
                .record(outcome_type);
            if history.len() > MAX_OUTCOME_HISTORY {
                Self::prune_old_outcomes(&mut history);
            }
        }
    }

    pub fn record_outcome_with_context(
        &self,
        memory_id: &str,
        outcome_type: OutcomeType,
        context_tags: &[String],
    ) {
        let delta = match outcome_type {
            OutcomeType::Helpful | OutcomeType::VeryHelpful => Some(1.0),
            OutcomeType::NotHelpful | OutcomeType::Harmful => Some(-0.5),
            OutcomeType::Neutral => None,
        };
        self.record_outcome(memory_id, outcome_type);
        if let Some(reward) = delta {
            self.learn_pattern(context_tags, reward);
        }
    }

    pub fn compute(&self, memory_id: &str) -> f64 {
        self.outcome_history
            .read()
            .ok()
            .and_then(|h| h.get(memory_id).map(Outcome::reward_score))
            .unwrap_or(0.5)
    }

    pub fn compute_with_context(&self, memory_id: &str, context_tags: &[String]) -> f64 {
        let base_score = self.compute(memory_id);
        let pattern_score = self.compute_pattern_score(context_tags);
        (base_score * 0.7 + pattern_score * 0.3).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub fn explain(&self, memory_id: &str) -> RewardExplanation {
        let score = self.compute(memory_id);
        let (helpful_count, total_count, last_outcome) = self
            .outcome_history
            .read()
            .ok()
            .and_then(|h| {
                h.get(memory_id)
                    .map(|o| (o.helpful_count, o.total_count, o.last_outcome.clone()))
            })
            .unwrap_or((0, 0, None));
        RewardExplanation {
            score,
            helpful_count,
            total_count,
            helpfulness_ratio: if total_count > 0 {
                f64::from(helpful_count) / f64::from(total_count)
            } else {
                0.5
            },
            last_outcome,
        }
    }

    pub fn get_top_performers(&self, limit: usize) -> Vec<(String, f64)> {
        let Ok(history) = self.outcome_history.read() else {
            return Vec::new();
        };
        let mut scores: Vec<_> = history
            .iter()
            .map(|(id, outcome)| (id.clone(), outcome.reward_score()))
            .collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        scores.truncate(limit);
        scores
    }

    fn learn_pattern(&self, tags: &[String], reward: f64) {
        if let Ok(mut patterns) = self.reward_patterns.write() {
            if let Some(pattern) = patterns.iter_mut().find(|p| p.matches(tags)) {
                pattern.update(reward);
                return;
            }
            patterns.push(RewardPattern::new(tags, reward));
            if patterns.len() > 1000 {
                patterns.sort_by(|a, b| b.strength.total_cmp(&a.strength));
                patterns.truncate(500);
            }
        }
    }

    fn compute_pattern_score(&self, tags: &[String]) -> f64 {
        let Ok(patterns) = self.reward_patterns.read() else {
            return 0.5;
        };
        let matching: Vec<_> = patterns.iter().filter(|p| p.matches(tags)).collect();
        if matching.is_empty() {
            return 0.5;
        }
        let total_strength: f64 = matching.iter().map(|p| p.strength.abs()).sum();
        if total_strength <= f64::EPSILON {
            return 0.5;
        }
        let weighted_sum: f64 = matching
            .iter()
            .map(|p| p.strength * (0.5 + p.strength.signum() * 0.5))
            .sum();
        (weighted_sum / total_strength).clamp(0.0, 1.0)
    }

    fn prune_old_outcomes(history: &mut HashMap<String, Outcome>) {
        let mut entries: Vec<_> = history
            .iter()
            .map(|(k, v)| (k.clone(), v.reward_score(), v.last_accessed))
            .collect();
        entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| b.2.cmp(&a.2)));
        let keep_count = MAX_OUTCOME_HISTORY * 4 / 5;
        let remove: HashSet<_> = entries
            .into_iter()
            .skip(keep_count)
            .map(|(id, _, _)| id)
            .collect();
        history.retain(|k, _| !remove.contains(k));
    }
}

/// Outcome tracking for a single memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Outcome {
    pub memory_id: String,
    pub total_count: u32,
    pub helpful_count: u32,
    pub very_helpful_count: u32,
    pub not_helpful_count: u32,
    pub harmful_count: u32,
    pub last_outcome: Option<OutcomeType>,
    pub last_accessed: DateTime<Utc>,
    pub created_at: DateTime<Utc>,
}

impl Outcome {
    fn new(memory_id: &str) -> Self {
        let now = Utc::now();
        Self {
            memory_id: memory_id.to_string(),
            total_count: 0,
            helpful_count: 0,
            very_helpful_count: 0,
            not_helpful_count: 0,
            harmful_count: 0,
            last_outcome: None,
            last_accessed: now,
            created_at: now,
        }
    }

    fn record(&mut self, outcome: OutcomeType) {
        self.total_count += 1;
        self.last_accessed = Utc::now();
        match &outcome {
            OutcomeType::Helpful => self.helpful_count += 1,
            OutcomeType::VeryHelpful => {
                self.helpful_count += 1;
                self.very_helpful_count += 1;
            }
            OutcomeType::NotHelpful => self.not_helpful_count += 1,
            OutcomeType::Harmful => self.harmful_count += 1,
            OutcomeType::Neutral => {}
        }
        self.last_outcome = Some(outcome);
    }

    fn reward_score(&self) -> f64 {
        if self.total_count == 0 {
            return 0.5;
        }
        let positive = f64::from(self.helpful_count) + f64::from(self.very_helpful_count) * 0.5;
        let negative = f64::from(self.not_helpful_count) + f64::from(self.harmful_count) * 2.0;
        let ratio = positive / (positive + negative + 1.0);
        let confidence = 1.0 - (1.0 / (f64::from(self.total_count) + 1.0));
        (0.5 * (1.0 - confidence) + ratio * confidence).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }
}

/// Recorded outcome categories.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum OutcomeType {
    VeryHelpful,
    Helpful,
    Neutral,
    NotHelpful,
    Harmful,
}

#[derive(Debug, Clone)]
struct RewardPattern {
    tags: HashSet<String>,
    strength: f64,
    observations: u32,
}

impl RewardPattern {
    fn new(tags: &[String], initial_reward: f64) -> Self {
        Self {
            tags: tags.iter().cloned().collect(),
            strength: initial_reward.clamp(-1.0, 1.0),
            observations: 1,
        }
    }

    fn matches(&self, tags: &[String]) -> bool {
        let tag_set: HashSet<_> = tags.iter().cloned().collect();
        let overlap = self.tags.intersection(&tag_set).count();
        let smaller = self.tags.len().min(tag_set.len());
        overlap >= 1 && overlap * 2 >= smaller
    }

    fn update(&mut self, reward: f64) {
        self.observations += 1;
        let alpha = 2.0 / (f64::from(self.observations) + 1.0);
        self.strength = self.strength * (1.0 - alpha) + reward * alpha;
    }
}

/// Transparency breakdown of reward scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardExplanation {
    pub score: f64,
    pub helpful_count: u32,
    pub total_count: u32,
    pub helpfulness_ratio: f64,
    pub last_outcome: Option<OutcomeType>,
}

impl RewardExplanation {
    pub fn explain(&self) -> String {
        if self.total_count == 0 {
            "No usage history yet. Default neutral score.".to_string()
        } else {
            format!(
                "Helpful {}/{} times ({:.0}%). Score: {:.2}",
                self.helpful_count,
                self.total_count,
                self.helpfulness_ratio * 100.0,
                self.score
            )
        }
    }
}

/// Focus and learning-mode attention signal.
#[derive(Debug)]
pub struct AttentionSignal {
    focus_detector: FocusDetector,
    learning_mode_active: Arc<RwLock<bool>>,
    sessions: Arc<RwLock<VecDeque<Session>>>,
}

impl Default for AttentionSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl AttentionSignal {
    pub fn new() -> Self {
        Self {
            focus_detector: FocusDetector::new(),
            learning_mode_active: Arc::new(RwLock::new(false)),
            sessions: Arc::new(RwLock::new(VecDeque::with_capacity(100))),
        }
    }

    pub fn compute(&self, access_pattern: &AccessPattern) -> f64 {
        let focus_score = self.focus_detector.compute_focus(access_pattern);
        let boost = if self.is_learning_mode() { 0.2 } else { 0.0 };
        (focus_score + boost).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub fn record_session_activity(&self, session: Session) {
        if let Ok(mut sessions) = self.sessions.write() {
            sessions.push_back(session);
            while sessions.len() > 100 {
                sessions.pop_front();
            }
        }
        self.update_learning_mode();
    }

    pub fn is_learning_mode(&self) -> bool {
        self.learning_mode_active.read().is_ok_and(|m| *m)
    }

    pub fn detect_learning_mode(&self, session: &Session) -> bool {
        let high_query_rate =
            f64::from(session.query_count) / session.duration_minutes.max(1.0) > 2.0;
        let diverse_access = session.unique_memories_accessed > 5;
        let reading_mode =
            (f64::from(session.edit_count) / f64::from(session.query_count.max(1))) < 0.3;
        let sustained = session.duration_minutes > 15.0;
        (u8::from(high_query_rate)
            + u8::from(diverse_access)
            + u8::from(reading_mode)
            + u8::from(sustained))
            >= 2
    }

    pub fn explain(&self, access_pattern: &AccessPattern) -> AttentionExplanation {
        let (access_frequency, session_depth, query_diversity) =
            self.focus_detector.get_focus_metrics(access_pattern);
        AttentionExplanation {
            score: self.compute(access_pattern),
            learning_mode_active: self.is_learning_mode(),
            access_frequency,
            session_depth,
            query_diversity,
        }
    }

    pub fn set_learning_mode(&self, active: bool) {
        if let Ok(mut mode) = self.learning_mode_active.write() {
            *mode = active;
        }
    }

    fn update_learning_mode(&self) {
        let Ok(sessions) = self.sessions.read() else {
            return;
        };
        let cutoff = Utc::now() - Duration::minutes(LEARNING_MODE_TIMEOUT_MINUTES);
        let recent: Vec<_> = sessions.iter().filter(|s| s.start_time > cutoff).collect();
        let learning_count = recent
            .iter()
            .filter(|s| self.detect_learning_mode(s))
            .count();
        let is_learning =
            !recent.is_empty() && usize_to_f64(learning_count) / usize_to_f64(recent.len()) > 0.5;
        if let Ok(mut mode) = self.learning_mode_active.write() {
            *mode = is_learning;
        }
    }
}

/// Access pattern data for attention analysis.
#[derive(Debug, Clone, Default)]
pub struct AccessPattern {
    pub memory_ids: Vec<String>,
    pub inter_access_times: Vec<f64>,
    pub queries: Vec<String>,
    pub duration_seconds: f64,
    pub sequential_access: bool,
    pub repeat_access_count: u32,
}

impl AccessPattern {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_access(&mut self, memory_id: impl Into<String>, time_since_last: f64) {
        self.memory_ids.push(memory_id.into());
        if time_since_last > 0.0 {
            self.inter_access_times.push(time_since_last);
        }
    }

    pub fn add_query(&mut self, query: impl Into<String>) {
        self.queries.push(query.into());
    }

    pub fn unique_memories(&self) -> usize {
        self.memory_ids.iter().collect::<HashSet<_>>().len()
    }

    pub fn avg_inter_access_time(&self) -> f64 {
        if self.inter_access_times.is_empty() {
            0.0
        } else {
            self.inter_access_times.iter().sum::<f64>()
                / usize_to_f64(self.inter_access_times.len())
        }
    }
}

/// Session data for learning-mode detection.
#[derive(Debug, Clone)]
pub struct Session {
    pub session_id: String,
    pub start_time: DateTime<Utc>,
    pub duration_minutes: f64,
    pub query_count: u32,
    pub edit_count: u32,
    pub unique_memories_accessed: u32,
    pub viewed_docs: bool,
    pub query_topics: Vec<String>,
}

impl Session {
    pub fn new(session_id: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            start_time: Utc::now(),
            duration_minutes: 0.0,
            query_count: 0,
            edit_count: 0,
            unique_memories_accessed: 0,
            viewed_docs: false,
            query_topics: Vec::new(),
        }
    }
}

#[derive(Debug)]
struct FocusDetector {
    baseline_inter_access: f64,
}

impl Default for FocusDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl FocusDetector {
    const fn new() -> Self {
        Self {
            baseline_inter_access: 60.0,
        }
    }

    fn compute_focus(&self, pattern: &AccessPattern) -> f64 {
        let (access_frequency, session_depth, query_diversity) = self.get_focus_metrics(pattern);
        let freq = (access_frequency * 0.5).min(1.0);
        let depth = (session_depth / 10.0).min(1.0);
        (freq * 0.4 + depth * 0.35 + query_diversity * 0.25).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    fn get_focus_metrics(&self, pattern: &AccessPattern) -> (f64, f64, f64) {
        let avg_time = pattern.avg_inter_access_time();
        let access_frequency = if avg_time > 0.0 {
            (self.baseline_inter_access / avg_time).min(2.0)
        } else {
            1.0
        };
        let session_depth = usize_to_f64(pattern.unique_memories());
        let unique_query_words: HashSet<String> = pattern
            .queries
            .iter()
            .flat_map(|q| {
                q.to_lowercase()
                    .split_whitespace()
                    .filter(|w| w.len() > 2)
                    .map(str::to_string)
                    .collect::<Vec<_>>()
            })
            .collect();
        let query_diversity = (usize_to_f64(unique_query_words.len()) / 20.0).min(1.0);
        (access_frequency, session_depth, query_diversity)
    }
}

/// Transparency breakdown of attention scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttentionExplanation {
    pub score: f64,
    pub learning_mode_active: bool,
    pub access_frequency: f64,
    pub session_depth: f64,
    pub query_diversity: f64,
}

impl AttentionExplanation {
    pub fn explain(&self) -> String {
        let focus_level = if self.score > 0.7 {
            "Highly focused"
        } else if self.score > 0.4 {
            "Moderately focused"
        } else {
            "Low focus"
        };
        let learning_str = if self.learning_mode_active {
            " (Learning mode active)"
        } else {
            ""
        };
        format!(
            "{focus_level}{learning_str} - Score: {:.2}. Access freq: {:.1}x, Depth: {:.0}, Diversity: {:.0}%",
            self.score,
            self.access_frequency,
            self.session_depth,
            self.query_diversity * 100.0
        )
    }
}

/// Composite multi-channel importance signaling system.
#[derive(Debug)]
pub struct ImportanceSignals {
    pub novelty: NoveltySignal,
    pub arousal: ArousalSignal,
    pub reward: RewardSignal,
    pub attention: AttentionSignal,
    weights: CompositeWeights,
}

impl Default for ImportanceSignals {
    fn default() -> Self {
        Self::new()
    }
}

impl ImportanceSignals {
    pub fn new() -> Self {
        Self {
            novelty: NoveltySignal::new(),
            arousal: ArousalSignal::new(),
            reward: RewardSignal::new(),
            attention: AttentionSignal::new(),
            weights: CompositeWeights::default(),
        }
    }

    pub fn with_weights(mut self, weights: CompositeWeights) -> Self {
        self.weights = weights;
        self
    }

    pub fn compute_importance(&self, content: &str, context: &Context) -> ImportanceScore {
        let _ = (content, context);
        ImportanceScore::not_scored(&self.weights)
    }

    pub fn compute_importance_explicit(
        &self,
        content: &str,
        context: &Context,
        memory_id: Option<&str>,
        access_pattern: Option<&AccessPattern>,
    ) -> ImportanceScore {
        let _ = (content, context, memory_id, access_pattern);
        ImportanceScore::not_scored(&self.weights)
    }

    pub fn learn_content(&mut self, content: &str) {
        let _ = content;
    }

    pub fn record_outcome(&self, memory_id: &str, outcome: OutcomeType) {
        self.reward.record_outcome(memory_id, outcome);
    }

    pub fn record_session(&self, session: Session) {
        self.attention.record_session_activity(session);
    }

    pub fn weights(&self) -> &CompositeWeights {
        &self.weights
    }

    pub fn set_weights(&mut self, weights: CompositeWeights) {
        self.weights = weights;
    }
}

/// Weights for composite importance calculation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompositeWeights {
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
}

impl Default for CompositeWeights {
    fn default() -> Self {
        Self {
            novelty: DEFAULT_NOVELTY_WEIGHT,
            arousal: DEFAULT_AROUSAL_WEIGHT,
            reward: DEFAULT_REWARD_WEIGHT,
            attention: DEFAULT_ATTENTION_WEIGHT,
        }
    }
}

impl CompositeWeights {
    pub fn new(novelty: f64, arousal: f64, reward: f64, attention: f64) -> Self {
        let total = novelty + arousal + reward + attention;
        if total.abs() <= f64::EPSILON {
            return Self::default();
        }
        Self {
            novelty: novelty / total,
            arousal: arousal / total,
            reward: reward / total,
            attention: attention / total,
        }
    }

    pub fn is_valid(&self) -> bool {
        let sum = self.novelty + self.arousal + self.reward + self.attention;
        (sum - 1.0).abs() < 0.01
    }

    pub fn normalize(&mut self) {
        let total = self.novelty + self.arousal + self.reward + self.attention;
        if total > 0.0 {
            self.novelty /= total;
            self.arousal /= total;
            self.reward /= total;
            self.attention /= total;
        }
    }
}

/// Composite importance score with channel breakdown.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceScore {
    pub composite: f64,
    pub novelty: f64,
    pub arousal: f64,
    pub reward: f64,
    pub attention: f64,
    pub encoding_boost: f64,
    pub consolidation_priority: ConsolidationPriority,
    pub weights_used: CompositeWeights,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub novelty_explanation: Option<NoveltyExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arousal_explanation: Option<ArousalExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reward_explanation: Option<RewardExplanation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attention_explanation: Option<AttentionExplanation>,
    pub computed_at: DateTime<Utc>,
}

/// Whether this build scores memory content words directly (`false` on Strata).
pub const TEXT_SCORING_COMPILED_IN: bool = false;

impl ImportanceScore {
    pub fn not_scored(weights: &CompositeWeights) -> Self {
        Self {
            composite: 0.0,
            novelty: 0.0,
            arousal: 0.0,
            reward: 0.0,
            attention: 0.0,
            encoding_boost: 1.0,
            consolidation_priority: ConsolidationPriority::Normal,
            weights_used: weights.clone(),
            novelty_explanation: None,
            arousal_explanation: None,
            reward_explanation: None,
            attention_explanation: None,
            computed_at: Utc::now(),
        }
    }

    pub fn summary(&self) -> String {
        let prio = match self.consolidation_priority {
            ConsolidationPriority::Critical => "CRITICAL",
            ConsolidationPriority::High => "High",
            ConsolidationPriority::Normal => "Normal",
            ConsolidationPriority::Low => "Low",
        };
        format!(
            "Importance: {:.2} (N:{:.0}% A:{:.0}% R:{:.0}% At:{:.0}%) - {prio} priority",
            self.composite,
            self.novelty * 100.0,
            self.arousal * 100.0,
            self.reward * 100.0,
            self.attention * 100.0,
        )
    }

    pub fn explain(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref n) = self.novelty_explanation {
            parts.push(format!("Novelty: {}", n.explain()));
        }
        if let Some(ref a) = self.arousal_explanation {
            parts.push(format!("Arousal: {}", a.explain()));
        }
        if let Some(ref r) = self.reward_explanation {
            parts.push(format!("Reward: {}", r.explain()));
        }
        if let Some(ref at) = self.attention_explanation {
            parts.push(format!("Attention: {}", at.explain()));
        }
        parts.join("\n")
    }

    pub fn dominant_signal(&self) -> &'static str {
        [
            (self.novelty * self.weights_used.novelty, "Novelty"),
            (self.arousal * self.weights_used.arousal, "Arousal"),
            (self.reward * self.weights_used.reward, "Reward"),
            (self.attention * self.weights_used.attention, "Attention"),
        ]
        .into_iter()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map_or("Unknown", |(_, name)| name)
    }
}

/// Priority levels for memory consolidation.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub enum ConsolidationPriority {
    Low,
    Normal,
    High,
    Critical,
}

impl ConsolidationPriority {
    pub const fn decay_modifier(&self) -> f64 {
        match self {
            Self::Critical => 0.5,
            Self::High => 0.75,
            Self::Normal => 1.0,
            Self::Low => 1.25,
        }
    }

    pub const fn retrieval_boost(&self) -> f64 {
        match self {
            Self::Critical => 1.3,
            Self::High => 1.15,
            Self::Normal => 1.0,
            Self::Low => 0.9,
        }
    }
}

/// Configuration for importance-aware encoding.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceEncodingConfig {
    pub enhanced_encoding_threshold: f64,
    pub max_encoding_boost: f64,
    pub importance_affects_stability: bool,
    pub stability_modifier_per_importance: f64,
}

impl Default for ImportanceEncodingConfig {
    fn default() -> Self {
        Self {
            enhanced_encoding_threshold: 0.6,
            max_encoding_boost: 1.5,
            importance_affects_stability: true,
            stability_modifier_per_importance: 0.5,
        }
    }
}

/// Configuration for importance-aware consolidation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceConsolidationConfig {
    pub prioritize_high_importance: bool,
    pub pruning_protection_threshold: f64,
    pub replay_importance_scaling: bool,
}

impl Default for ImportanceConsolidationConfig {
    fn default() -> Self {
        Self {
            prioritize_high_importance: true,
            pruning_protection_threshold: 0.7,
            replay_importance_scaling: true,
        }
    }
}

/// Configuration for importance-aware retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImportanceRetrievalConfig {
    pub importance_ranking_weight: f64,
    pub apply_priority_boost: bool,
    pub include_importance_breakdown: bool,
}

impl Default for ImportanceRetrievalConfig {
    fn default() -> Self {
        Self {
            importance_ranking_weight: 0.2,
            apply_priority_boost: true,
            include_importance_breakdown: true,
        }
    }
}
