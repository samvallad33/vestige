use super::{
    Arc, CaptureResult, CaptureWindow, CapturedMemory, DateTime, HashMap, ImportanceCluster,
    ImportanceEvent, RwLock, SynapticTag, SynapticTaggingConfig, TaggingStats, Utc,
};

/// Thread-safe Synaptic Tagging and Capture (STC) engine.
pub struct SynapticTaggingSystem {
    pub(super) tags: Arc<RwLock<HashMap<String, SynapticTag>>>,
    pub(super) clusters: Arc<RwLock<Vec<ImportanceCluster>>>,
    pub(super) config: SynapticTaggingConfig,
    pub(super) stats: Arc<RwLock<TaggingStats>>,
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

    pub(super) fn insert_tag(&self, tag: SynapticTag, count_created: bool) -> SynapticTag {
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

    pub(super) fn tag_is_active(&self, tag: &SynapticTag) -> bool {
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

    pub(super) fn sweep_for_capture_internal(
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
