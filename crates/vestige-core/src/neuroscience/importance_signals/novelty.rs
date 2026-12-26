use super::{
    Arc, Context, DEFAULT_NOVELTY_THRESHOLD, Deserialize, HashMap, MAX_IMPORTANCE,
    MAX_PREDICTION_PATTERNS, MIN_IMPORTANCE, PATTERN_DECAY_RATE, RwLock, Serialize, usize_to_f64,
};

/// Prediction-error novelty signal.
#[derive(Debug)]
pub struct NoveltySignal {
    pub(super) prediction_model: PredictionModel,
    pub(super) novelty_threshold: f64,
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

    pub(super) fn compute_context_modifier(content: &str, context: &Context) -> f64 {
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
pub(super) struct PredictionModel {
    pub(super) patterns: Arc<RwLock<HashMap<String, u32>>>,
    pub(super) total_count: Arc<RwLock<u64>>,
    pub(super) ngram_size: usize,
}

impl PredictionModel {
    pub(super) fn new() -> Self {
        Self {
            patterns: Arc::new(RwLock::new(HashMap::new())),
            total_count: Arc::new(RwLock::new(0)),
            ngram_size: 3,
        }
    }

    pub(super) fn learn(&self, content: &str) {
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

    pub(super) fn compute_prediction_error(&self, content: &str) -> f64 {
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

    pub(super) fn pattern_coverage(&self, content: &str) -> f64 {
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

    pub(super) fn find_novel_patterns(&self, content: &str) -> Vec<String> {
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

    pub(super) fn find_familiar_patterns(&self, content: &str) -> Vec<String> {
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

    pub(super) fn extract_ngrams(&self, content: &str) -> Vec<String> {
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

    pub(super) fn apply_decay(patterns: &mut HashMap<String, u32>) {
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
