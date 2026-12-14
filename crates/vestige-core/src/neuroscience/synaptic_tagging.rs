//! Synaptic Tagging and Capture (STC) — retroactive importance consolidation.

use std::collections::HashMap;
use std::sync::{Arc, RwLock};

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};

const DEFAULT_BACKWARD_HOURS: f64 = 9.0;
const DEFAULT_FORWARD_HOURS: f64 = 2.0;
const DEFAULT_TAG_LIFETIME_HOURS: f64 = 12.0;
const DEFAULT_PRP_THRESHOLD: f64 = 0.7;
const DEFAULT_MIN_TAG_STRENGTH: f64 = 0.3;
const DEFAULT_MAX_CLUSTER_SIZE: usize = 50;

/// Decay function for synaptic tag strength.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum DecayFunction {
    #[default]
    Exponential,
    Linear,
    Power,
    Logarithmic,
}

impl DecayFunction {
    pub fn apply(&self, initial_strength: f64, hours_elapsed: f64, lifetime_hours: f64) -> f64 {
        if hours_elapsed <= 0.0 {
            return initial_strength;
        }
        if hours_elapsed >= lifetime_hours {
            return 0.0;
        }
        let (t, l) = (hours_elapsed, lifetime_hours);
        let decayed = match self {
            Self::Exponential => initial_strength * (-(4.605 / l) * t).exp(),
            Self::Linear => initial_strength * (1.0 - t / l),
            Self::Power => initial_strength * (1.0 + t / l).powf(-0.5),
            Self::Logarithmic => initial_strength * (1.0 - (1.0 + t).ln() / (1.0 + l).ln()),
        };
        decayed.clamp(0.0, 1.0)
    }
}

/// Temporary molecular marker flagging a memory as eligible for retroactive capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SynapticTag {
    pub memory_id: String,
    pub created_at: DateTime<Utc>,
    pub tag_strength: f64,
    pub initial_strength: f64,
    pub captured: bool,
    pub capture_event: Option<String>,
    pub captured_at: Option<DateTime<Utc>>,
    pub encoding_context: Option<String>,
}

impl SynapticTag {
    pub fn new(memory_id: &str) -> Self {
        Self::build(memory_id, 1.0, None)
    }

    pub fn with_strength(memory_id: &str, strength: f64) -> Self {
        Self::build(memory_id, strength.clamp(0.0, 1.0), None)
    }

    pub fn with_context(memory_id: &str, context: &str) -> Self {
        Self::build(memory_id, 1.0, Some(context.to_string()))
    }

    fn build(memory_id: &str, strength: f64, encoding_context: Option<String>) -> Self {
        Self {
            memory_id: memory_id.to_string(),
            created_at: Utc::now(),
            tag_strength: strength,
            initial_strength: strength,
            captured: false,
            capture_event: None,
            captured_at: None,
            encoding_context,
        }
    }

    pub fn current_strength(&self, decay_fn: DecayFunction, lifetime_hours: f64) -> f64 {
        decay_fn.apply(self.initial_strength, self.age_hours(), lifetime_hours)
    }

    pub fn is_active(
        &self,
        decay_fn: DecayFunction,
        lifetime_hours: f64,
        min_strength: f64,
    ) -> bool {
        !self.captured && self.current_strength(decay_fn, lifetime_hours) >= min_strength
    }

    pub fn capture(&mut self, event_id: &str) {
        self.captured = true;
        self.capture_event = Some(event_id.to_string());
        self.captured_at = Some(Utc::now());
    }

    pub fn age_hours(&self) -> f64 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "elapsed milliseconds converted to f64 hours"
        )]
        let ms = (Utc::now() - self.created_at).num_milliseconds() as f64;
        ms / 3_600_000.0
    }
}

/// Asymmetric backward/forward temporal window for PRP capture.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CaptureWindow {
    pub backward_hours: f64,
    pub forward_hours: f64,
    pub decay_function: DecayFunction,
}

impl Default for CaptureWindow {
    fn default() -> Self {
        Self::new(DEFAULT_BACKWARD_HOURS, DEFAULT_FORWARD_HOURS)
    }
}

impl CaptureWindow {
    pub const fn new(backward_hours: f64, forward_hours: f64) -> Self {
        Self {
            backward_hours,
            forward_hours,
            decay_function: DecayFunction::Exponential,
        }
    }

    pub const fn with_decay(
        backward_hours: f64,
        forward_hours: f64,
        decay_fn: DecayFunction,
    ) -> Self {
        Self {
            backward_hours,
            forward_hours,
            decay_function: decay_fn,
        }
    }

    pub fn capture_probability(
        &self,
        memory_time: DateTime<Utc>,
        event_time: DateTime<Utc>,
    ) -> Option<f64> {
        #[allow(
            clippy::cast_precision_loss,
            reason = "elapsed minutes converted to f64 hours for capture decay"
        )]
        let diff_hours = (event_time - memory_time).num_minutes() as f64 / 60.0;
        let (dist, bound) = if diff_hours > 0.0 {
            (diff_hours, self.backward_hours)
        } else {
            (diff_hours.abs(), self.forward_hours)
        };
        (dist <= bound).then(|| self.decay_function.apply(1.0, dist, bound))
    }

    fn shift_bounded(
        event_time: DateTime<Utc>,
        hours: f64,
        forward: bool,
        fallback: DateTime<Utc>,
    ) -> DateTime<Utc> {
        let mins = hours * 60.0;
        if !mins.is_finite() || mins.abs() > 1e13 {
            return fallback;
        }
        #[allow(
            clippy::cast_possible_truncation,
            reason = "finite minutes bounded by 1e13 fits safely inside i64"
        )]
        let mins_i64 = mins as i64;
        Duration::try_minutes(mins_i64)
            .and_then(|d| {
                if forward {
                    event_time.checked_add_signed(d)
                } else {
                    event_time.checked_sub_signed(d)
                }
            })
            .unwrap_or(fallback)
    }

    pub fn window_start(&self, event_time: DateTime<Utc>) -> DateTime<Utc> {
        Self::shift_bounded(
            event_time,
            self.backward_hours,
            false,
            DateTime::<Utc>::MIN_UTC,
        )
    }

    pub fn window_end(&self, event_time: DateTime<Utc>) -> DateTime<Utc> {
        Self::shift_bounded(
            event_time,
            self.forward_hours,
            true,
            DateTime::<Utc>::MAX_UTC,
        )
    }

    pub fn is_in_window(&self, memory_time: DateTime<Utc>, event_time: DateTime<Utc>) -> bool {
        memory_time >= self.window_start(event_time) && memory_time <= self.window_end(event_time)
    }
}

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
    fn build(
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

/// Thread-safe Synaptic Tagging and Capture (STC) engine.
pub struct SynapticTaggingSystem {
    tags: Arc<RwLock<HashMap<String, SynapticTag>>>,
    clusters: Arc<RwLock<Vec<ImportanceCluster>>>,
    config: SynapticTaggingConfig,
    stats: Arc<RwLock<TaggingStats>>,
}

impl Default for SynapticTaggingSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl SynapticTaggingSystem {
    pub fn new() -> Self {
        Self::with_config(SynapticTaggingConfig::default())
    }

    pub fn with_config(config: SynapticTaggingConfig) -> Self {
        Self {
            tags: Arc::new(RwLock::new(HashMap::new())),
            clusters: Arc::new(RwLock::new(Vec::new())),
            config,
            stats: Arc::new(RwLock::new(TaggingStats::default())),
        }
    }

    pub fn config(&self) -> &SynapticTaggingConfig {
        &self.config
    }
    pub fn set_config(&mut self, config: SynapticTaggingConfig) {
        self.config = config;
    }

    fn insert_tag(&self, tag: SynapticTag, count_created: bool) -> SynapticTag {
        let len = if let Ok(mut tags) = self.tags.write() {
            tags.insert(tag.memory_id.clone(), tag.clone());
            tags.len()
        } else {
            0
        };
        if let Ok(mut stats) = self.stats.write() {
            if count_created {
                stats.total_tags_created += 1;
            }
            stats.active_tags = len;
        }
        tag
    }

    pub fn tag_memory(&mut self, memory_id: &str) -> SynapticTag {
        self.insert_tag(SynapticTag::new(memory_id), true)
    }

    pub fn tag_memory_with_strength(&mut self, memory_id: &str, strength: f64) -> SynapticTag {
        self.insert_tag(SynapticTag::with_strength(memory_id, strength), true)
    }

    pub fn tag_memory_with_context(&mut self, memory_id: &str, context: &str) -> SynapticTag {
        self.insert_tag(SynapticTag::with_context(memory_id, context), true)
    }

    pub fn restore_tag(&mut self, tag: SynapticTag) {
        self.insert_tag(tag, false);
    }

    pub fn remove_tag(&mut self, memory_id: &str) -> Option<SynapticTag> {
        let (removed, len) = if let Ok(mut tags) = self.tags.write() {
            (tags.remove(memory_id), tags.len())
        } else {
            (None, 0)
        };
        if let Ok(mut stats) = self.stats.write() {
            stats.active_tags = len;
        }
        removed
    }

    fn tag_is_active(&self, tag: &SynapticTag) -> bool {
        tag.is_active(
            self.config.capture_window.decay_function,
            self.config.tag_lifetime_hours,
            self.config.min_tag_strength,
        )
    }

    pub fn trigger_prp(&mut self, event: ImportanceEvent) -> CaptureResult {
        let start = std::time::Instant::now();
        if event.strength < self.config.prp_threshold {
            return CaptureResult {
                event,
                captured_memories: Vec::new(),
                considered_count: 0,
                cluster: None,
                processing_time_us: u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX),
            };
        }

        let (captured, considered_count) = self.sweep_for_capture_internal(&event);

        if let Ok(mut stats) = self.stats.write() {
            stats.total_events += 1;
            stats.total_captures += u64::try_from(captured.len()).unwrap_or(u64::MAX);
            #[allow(
                clippy::cast_precision_loss,
                reason = "total_events u64 rolling average denominator"
            )]
            let total = stats.total_events as f64;
            let cap_f = f64::from(u32::try_from(captured.len()).unwrap_or(u32::MAX));
            stats.average_captures_per_event =
                (stats.average_captures_per_event * (total - 1.0) + cap_f) / total;
            if considered_count > 0 {
                let con_f = f64::from(u32::try_from(considered_count).unwrap_or(u32::MAX));
                stats.average_capture_rate =
                    (stats.average_capture_rate * (total - 1.0) + (cap_f / con_f)) / total;
            }
        }

        let cluster = if self.config.enable_clustering && !captured.is_empty() {
            let cluster = ImportanceCluster::new(&event, &captured);
            if let Ok(mut clusters) = self.clusters.write() {
                clusters.push(cluster.clone());
            }
            if let Ok(mut stats) = self.stats.write() {
                stats.total_clusters += 1;
            }
            Some(cluster)
        } else {
            None
        };

        CaptureResult {
            event,
            captured_memories: captured,
            considered_count,
            cluster,
            processing_time_us: u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX),
        }
    }

    fn sweep_for_capture_internal(
        &mut self,
        event: &ImportanceEvent,
    ) -> (Vec<CapturedMemory>, usize) {
        let mut captured = Vec::new();
        let mut considered = 0;
        let mult = event.event_type.capture_radius_multiplier();
        let effective_window = CaptureWindow::new(
            self.config.capture_window.backward_hours * mult,
            self.config.capture_window.forward_hours * mult,
        );

        if let Ok(mut tags) = self.tags.write() {
            let event_id = event.event_id();
            for tag in tags.values_mut() {
                if tag.captured || !effective_window.is_in_window(tag.created_at, event.timestamp) {
                    continue;
                }
                considered += 1;
                let current_strength = tag.current_strength(
                    self.config.capture_window.decay_function,
                    self.config.tag_lifetime_hours,
                );
                if current_strength < self.config.min_tag_strength {
                    continue;
                }
                let capture_prob = effective_window
                    .capture_probability(tag.created_at, event.timestamp)
                    .unwrap_or(0.0);
                let capture_score = current_strength * capture_prob * event.strength;
                if capture_score >= self.config.min_tag_strength {
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "temporal distance minutes converted to f64 hours"
                    )]
                    let temporal_distance =
                        (event.timestamp - tag.created_at).num_minutes() as f64 / 60.0;
                    let consolidated_importance =
                        (capture_score * 0.6 + event.strength * 0.4).min(1.0);
                    tag.capture(&event_id);
                    captured.push(CapturedMemory {
                        memory_id: tag.memory_id.clone(),
                        encoded_at: tag.created_at,
                        capture_event_id: event_id.clone(),
                        capture_event_type: event.event_type,
                        captured_at: Utc::now(),
                        capture_probability: capture_prob,
                        tag_strength_at_capture: current_strength,
                        consolidated_importance,
                        temporal_distance_hours: temporal_distance,
                    });
                    if captured.len() >= self.config.max_cluster_size {
                        break;
                    }
                }
            }
        }
        (captured, considered)
    }

    pub fn sweep_for_capture(&mut self, center_time: DateTime<Utc>) -> Vec<String> {
        self.tags.read().ok().map_or_else(Vec::new, |tags| {
            tags.values()
                .filter(|tag| {
                    !tag.captured
                        && self
                            .config
                            .capture_window
                            .is_in_window(tag.created_at, center_time)
                        && self.tag_is_active(tag)
                })
                .map(|tag| tag.memory_id.clone())
                .collect()
        })
    }

    pub fn decay_tags(&mut self) {
        let mut expired_count = 0;
        let len = if let Ok(mut tags) = self.tags.write() {
            tags.retain(|_, tag| {
                if tag.captured {
                    return tag
                        .captured_at
                        .is_some_and(|at| (Utc::now() - at).num_hours() < 24);
                }
                let current_strength = tag.current_strength(
                    self.config.capture_window.decay_function,
                    self.config.tag_lifetime_hours,
                );
                if current_strength < self.config.min_tag_strength * 0.1 {
                    expired_count += 1;
                    return false;
                }
                tag.tag_strength = current_strength;
                true
            });
            tags.len()
        } else {
            0
        };
        if let Ok(mut stats) = self.stats.write() {
            stats.tags_expired += expired_count;
            stats.active_tags = len;
            stats.last_cleanup = Some(Utc::now());
        }
    }

    pub fn get_tag(&self, memory_id: &str) -> Option<SynapticTag> {
        self.tags.read().ok()?.get(memory_id).cloned()
    }

    pub fn has_active_tag(&self, memory_id: &str) -> bool {
        self.get_tag(memory_id)
            .is_some_and(|tag| self.tag_is_active(&tag))
    }

    pub fn is_captured(&self, memory_id: &str) -> bool {
        self.get_tag(memory_id).is_some_and(|t| t.captured)
    }

    pub fn get_active_tags(&self) -> Vec<SynapticTag> {
        self.tags.read().ok().map_or_else(Vec::new, |tags| {
            tags.values()
                .filter(|tag| self.tag_is_active(tag))
                .cloned()
                .collect()
        })
    }

    pub fn get_captured_tags(&self) -> Vec<SynapticTag> {
        self.tags.read().ok().map_or_else(Vec::new, |tags| {
            tags.values().filter(|tag| tag.captured).cloned().collect()
        })
    }

    pub fn get_clusters_for_memory(&self, memory_id: &str) -> Vec<ImportanceCluster> {
        self.clusters.read().ok().map_or_else(Vec::new, |clusters| {
            clusters
                .iter()
                .filter(|c| c.contains(memory_id))
                .cloned()
                .collect()
        })
    }

    pub fn get_all_clusters(&self) -> Vec<ImportanceCluster> {
        self.clusters
            .read()
            .ok()
            .map_or_else(Vec::new, |c| c.clone())
    }

    pub fn stats(&self) -> TaggingStats {
        self.stats
            .read()
            .ok()
            .map_or_else(TaggingStats::default, |s| s.clone())
    }

    pub fn clear(&mut self) {
        if let Ok(mut tags) = self.tags.write() {
            tags.clear();
        }
        if let Ok(mut clusters) = self.clusters.write() {
            clusters.clear();
        }
        if let Ok(mut stats) = self.stats.write() {
            *stats = TaggingStats::default();
        }
    }

    pub fn get_capture_candidates(&self, start: DateTime<Utc>, end: DateTime<Utc>) -> Vec<String> {
        self.tags.read().ok().map_or_else(Vec::new, |tags| {
            tags.values()
                .filter(|tag| {
                    !tag.captured
                        && tag.created_at >= start
                        && tag.created_at <= end
                        && self.tag_is_active(tag)
                })
                .map(|tag| tag.memory_id.clone())
                .collect()
        })
    }

    pub fn tag_memories(&mut self, memory_ids: &[&str]) -> Vec<SynapticTag> {
        memory_ids.iter().map(|id| self.tag_memory(id)).collect()
    }

    pub fn trigger_prp_batch(&mut self, events: Vec<ImportanceEvent>) -> Vec<CaptureResult> {
        events.into_iter().map(|e| self.trigger_prp(e)).collect()
    }
}
