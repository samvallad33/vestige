use super::{
    Deserialize, HashMap, HashSet, MAX_IMPORTANCE, MIN_IMPORTANCE, NEGATIONS, SentimentResult,
    Serialize, usize_to_f64,
};

/// Emotional intensity arousal signal.
#[derive(Debug)]
pub struct ArousalSignal {
    pub(super) sentiment_analyzer: SentimentAnalyzer,
    pub(super) intensity_keywords: HashSet<String>,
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

    pub(super) fn compute_keyword_intensity(&self, content: &str) -> f64 {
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

    pub(super) fn compute_punctuation_intensity(content: &str) -> f64 {
        let char_count = usize_to_f64(content.chars().count().max(1));
        let excl = usize_to_f64(content.matches('!').count());
        let quest = usize_to_f64(content.matches('?').count());
        let multi = (usize_to_f64(content.matches("!!").count())
            + usize_to_f64(content.matches("??").count()))
            * 2.0;
        ((excl + quest + multi) / char_count * 20.0).min(1.0)
    }

    pub(super) fn compute_capitalization_intensity(content: &str) -> f64 {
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
    pub(super) positive_words: HashMap<String, f64>,
    pub(super) negative_words: HashMap<String, f64>,
    pub(super) negation_words: HashSet<String>,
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
