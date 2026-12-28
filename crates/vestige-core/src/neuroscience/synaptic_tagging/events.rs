use super::{
    CaptureWindow, DEFAULT_MAX_CLUSTER_SIZE, DEFAULT_MIN_TAG_STRENGTH, DEFAULT_PRP_THRESHOLD,
    DEFAULT_TAG_LIFETIME_HOURS, DateTime, Deserialize, Serialize, Utc,
};

/// Categories of events that trigger PRP production.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ImportanceEventType {
    UserFlag,
    EmotionalContent,
    NoveltySpike,
    RepeatedAccess,
    CrossReference,
    TemporalProximity,
}

impl ImportanceEventType {
    pub const fn base_strength(&self) -> f64 {
        match self {
            Self::UserFlag => 1.0,
            Self::NoveltySpike => 0.9,
            Self::EmotionalContent => 0.8,
            Self::RepeatedAccess => 0.75,
            Self::CrossReference => 0.6,
            Self::TemporalProximity => 0.5,
        }
    }

    pub const fn capture_radius_multiplier(&self) -> f64 {
        match self {
            Self::EmotionalContent => 1.5,
            Self::UserFlag | Self::CrossReference => 1.0,
            Self::RepeatedAccess => 1.2,
            Self::TemporalProximity => 0.8,
            Self::NoveltySpike => 0.7,
        }
    }
}

impl std::fmt::Display for ImportanceEventType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let label = match self {
            Self::UserFlag => "user_flag",
            Self::EmotionalContent => "emotional",
            Self::NoveltySpike => "novelty",
            Self::RepeatedAccess => "repeated",
            Self::CrossReference => "cross_ref",
            Self::TemporalProximity => "temporal",
        };
        f.write_str(label)
    }
}

/// Event that triggers PRP production and sweeps nearby synaptic tags.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportanceEvent {
    pub event_type: ImportanceEventType,
    pub memory_id: Option<String>,
    pub timestamp: DateTime<Utc>,
    pub strength: f64,
    pub context: Option<String>,
}

impl ImportanceEvent {
    pub(super) fn build(
        event_type: ImportanceEventType,
        memory_id: Option<&str>,
        strength: f64,
        context: Option<String>,
    ) -> Self {
        Self {
            event_type,
            memory_id: memory_id.map(str::to_string),
            timestamp: Utc::now(),
            strength: strength.clamp(0.0, 1.0),
            context,
        }
    }

    pub fn new(event_type: ImportanceEventType) -> Self {
        Self::build(event_type, None, event_type.base_strength(), None)
    }

    pub fn for_memory(memory_id: &str, event_type: ImportanceEventType) -> Self {
        Self::build(
            event_type,
            Some(memory_id),
            event_type.base_strength(),
            None,
        )
    }

    pub fn with_strength(event_type: ImportanceEventType, strength: f64) -> Self {
        Self::build(event_type, None, strength, None)
    }

    pub fn user_flag(memory_id: &str, context: Option<&str>) -> Self {
        Self::build(
            ImportanceEventType::UserFlag,
            Some(memory_id),
            1.0,
            context.map(str::to_string),
        )
    }

    pub fn emotional(memory_id: &str, sentiment_magnitude: f64) -> Self {
        Self::build(
            ImportanceEventType::EmotionalContent,
            Some(memory_id),
            sentiment_magnitude,
            None,
        )
    }

    pub fn novelty(memory_id: &str, prediction_error: f64) -> Self {
        Self::build(
            ImportanceEventType::NoveltySpike,
            Some(memory_id),
            prediction_error,
            None,
        )
    }

    pub fn repeated_access(memory_id: &str, access_count: u32) -> Self {
        Self::build(
            ImportanceEventType::RepeatedAccess,
            Some(memory_id),
            (f64::from(access_count) / 5.0).min(1.0),
            Some(format!("{access_count} accesses")),
        )
    }

    pub fn event_id(&self) -> String {
        format!(
            "{}-{}-{}",
            self.event_type,
            self.timestamp.timestamp_millis(),
            self.memory_id.as_deref().unwrap_or("none")
        )
    }
}

/// Memory retroactively consolidated by an importance event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapturedMemory {
    pub memory_id: String,
    pub encoded_at: DateTime<Utc>,
    pub capture_event_id: String,
    pub capture_event_type: ImportanceEventType,
    pub captured_at: DateTime<Utc>,
    pub capture_probability: f64,
    pub tag_strength_at_capture: f64,
    pub consolidated_importance: f64,
    pub temporal_distance_hours: f64,
}

impl CapturedMemory {
    pub fn is_backward_capture(&self) -> bool {
        self.temporal_distance_hours > 0.0
    }
    pub fn is_forward_capture(&self) -> bool {
        self.temporal_distance_hours < 0.0
    }
}

/// Cluster of memories consolidated around one importance event.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportanceCluster {
    pub cluster_id: String,
    pub trigger_event_id: String,
    pub trigger_event_type: ImportanceEventType,
    pub center_time: DateTime<Utc>,
    pub memory_ids: Vec<String>,
    pub average_importance: f64,
    pub created_at: DateTime<Utc>,
    pub temporal_span_hours: f64,
}

impl ImportanceCluster {
    pub fn new(trigger_event: &ImportanceEvent, captured: &[CapturedMemory]) -> Self {
        let memory_ids: Vec<String> = captured.iter().map(|c| c.memory_id.clone()).collect();
        let average_importance = if captured.is_empty() {
            0.0
        } else {
            captured
                .iter()
                .map(|c| c.consolidated_importance)
                .sum::<f64>()
                / f64::from(u32::try_from(captured.len()).unwrap_or(u32::MAX))
        };
        let temporal_span_hours = if captured.len() < 2 {
            0.0
        } else if let (Some(min_t), Some(max_t)) = (
            captured.iter().map(|c| c.encoded_at).min(),
            captured.iter().map(|c| c.encoded_at).max(),
        ) {
            #[allow(
                clippy::cast_precision_loss,
                reason = "elapsed minutes converted to f64 hours for cluster span"
            )]
            let mins = (max_t - min_t).num_minutes() as f64;
            mins / 60.0
        } else {
            0.0
        };

        Self {
            cluster_id: uuid::Uuid::new_v4().to_string(),
            trigger_event_id: trigger_event.event_id(),
            trigger_event_type: trigger_event.event_type,
            center_time: trigger_event.timestamp,
            memory_ids,
            average_importance,
            created_at: Utc::now(),
            temporal_span_hours,
        }
    }

    pub fn size(&self) -> usize {
        self.memory_ids.len()
    }
    pub fn contains(&self, memory_id: &str) -> bool {
        self.memory_ids.iter().any(|id| id == memory_id)
    }
}

/// Result of a PRP trigger sweep.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureResult {
    pub event: ImportanceEvent,
    pub captured_memories: Vec<CapturedMemory>,
    pub considered_count: usize,
    pub cluster: Option<ImportanceCluster>,
    pub processing_time_us: u64,
}

impl CaptureResult {
    pub fn captured_count(&self) -> usize {
        self.captured_memories.len()
    }
    pub fn has_captures(&self) -> bool {
        !self.captured_memories.is_empty()
    }
    pub fn capture_rate(&self) -> f64 {
        if self.considered_count == 0 {
            0.0
        } else {
            f64::from(u32::try_from(self.captured_memories.len()).unwrap_or(u32::MAX))
                / f64::from(u32::try_from(self.considered_count).unwrap_or(u32::MAX))
        }
    }
}

/// Configuration for the Synaptic Tagging System.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynapticTaggingConfig {
    pub capture_window: CaptureWindow,
    pub prp_threshold: f64,
    pub tag_lifetime_hours: f64,
    pub min_tag_strength: f64,
    pub max_cluster_size: usize,
    pub enable_clustering: bool,
    pub auto_decay: bool,
    pub cleanup_interval_hours: f64,
}

impl Default for SynapticTaggingConfig {
    fn default() -> Self {
        Self {
            capture_window: CaptureWindow::default(),
            prp_threshold: DEFAULT_PRP_THRESHOLD,
            tag_lifetime_hours: DEFAULT_TAG_LIFETIME_HOURS,
            min_tag_strength: DEFAULT_MIN_TAG_STRENGTH,
            max_cluster_size: DEFAULT_MAX_CLUSTER_SIZE,
            enable_clustering: true,
            auto_decay: true,
            cleanup_interval_hours: 1.0,
        }
    }
}

/// Runtime statistics for the synaptic tagging system.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TaggingStats {
    pub total_tags_created: u64,
    pub active_tags: usize,
    pub total_captures: u64,
    pub total_events: u64,
    pub total_clusters: u64,
    pub average_capture_rate: f64,
    pub average_captures_per_event: f64,
    pub tags_expired: u64,
    pub last_cleanup: Option<DateTime<Utc>>,
}
