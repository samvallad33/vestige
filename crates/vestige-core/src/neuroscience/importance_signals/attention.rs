use super::{
    Arc, DateTime, Deserialize, Duration, HashSet, LEARNING_MODE_TIMEOUT_MINUTES, MAX_IMPORTANCE,
    MIN_IMPORTANCE, RwLock, Serialize, Utc, VecDeque, usize_to_f64,
};

/// Focus and learning-mode attention signal.
#[derive(Debug)]
pub struct AttentionSignal {
    pub(super) focus_detector: FocusDetector,
    pub(super) learning_mode_active: Arc<RwLock<bool>>,
    pub(super) sessions: Arc<RwLock<VecDeque<Session>>>,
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

    pub(super) fn update_learning_mode(&self) {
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
pub(super) struct FocusDetector {
    pub(super) baseline_inter_access: f64,
}

impl Default for FocusDetector {
    fn default() -> Self {
        Self::new()
    }
}

impl FocusDetector {
    pub(super) const fn new() -> Self {
        Self {
            baseline_inter_access: 60.0,
        }
    }

    pub(super) fn compute_focus(&self, pattern: &AccessPattern) -> f64 {
        let (access_frequency, session_depth, query_diversity) = self.get_focus_metrics(pattern);
        let freq = (access_frequency * 0.5).min(1.0);
        let depth = (session_depth / 10.0).min(1.0);
        (freq * 0.4 + depth * 0.35 + query_diversity * 0.25).clamp(MIN_IMPORTANCE, MAX_IMPORTANCE)
    }

    pub(super) fn get_focus_metrics(&self, pattern: &AccessPattern) -> (f64, f64, f64) {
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
