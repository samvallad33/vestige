use super::{
    ActivityStats, ActivityTracker, Arc, CONNECTION_DECAY_FACTOR, ConnectionGraph,
    ConnectionReason, ConnectionStats, ConsolidationReport, ConsolidationScheduler,
    DEFAULT_CONSOLIDATION_INTERVAL_HOURS, DreamMemory, Duration, HashMap, Instant,
    MAX_REPLAY_MEMORIES, MIN_BRIEF_IDLE_MINS, MIN_CONNECTION_STRENGTH,
    MIN_SIMILARITY_FOR_CONNECTION, MemoryDreamer, MemoryReplay, Pattern, PatternType, RwLock, Utc,
    Uuid, calculate_memory_similarity, usize_to_f64,
};

impl ConsolidationScheduler {
    pub fn new() -> Self {
        let interval = Duration::hours(DEFAULT_CONSOLIDATION_INTERVAL_HOURS);
        Self {
            last_consolidation: Utc::now() - interval,
            consolidation_interval: interval,
            activity_tracker: ActivityTracker::new(),
            consolidation_history: Vec::new(),
            auto_enabled: true,
            dreamer: MemoryDreamer::new(),
            connections: Arc::new(RwLock::new(ConnectionGraph::new())),
        }
    }

    pub fn with_interval(interval_hours: i64) -> Self {
        let mut scheduler = Self::new();
        scheduler.consolidation_interval = Duration::hours(interval_hours);
        scheduler
    }

    pub fn record_activity(&mut self) {
        self.activity_tracker.record_activity();
    }

    pub fn should_consolidate(&self) -> bool {
        if !self.auto_enabled {
            return false;
        }
        let time_since_last = Utc::now() - self.last_consolidation;
        let is_idle = self.activity_tracker.is_idle();
        if time_since_last >= self.consolidation_interval && is_idle {
            return true;
        }
        let briefly_idle = self
            .activity_tracker
            .time_since_last_activity()
            .is_none_or(|d| d >= Duration::minutes(MIN_BRIEF_IDLE_MINS));
        (time_since_last >= Duration::hours(6) && briefly_idle)
            || (time_since_last >= Duration::hours(2) && briefly_idle && !is_idle)
    }

    pub fn should_consolidate_force(&self) -> bool {
        Utc::now() - self.last_consolidation >= self.consolidation_interval
    }

    pub async fn run_consolidation_cycle(
        &mut self,
        memories: &[DreamMemory],
    ) -> ConsolidationReport {
        let start = Instant::now();
        let replay = Self::stage1_replay(memories);
        let stage2_connections = self.stage2_cross_reference(memories, &replay);
        let stage3_strengthened = self.stage3_strengthen(&replay);
        let stage4_pruned = self.stage4_prune();
        let stage5_transferred = self.stage5_transfer(memories);
        let dream_result = Some(self.dreamer.dream(memories).await);

        let now = Utc::now();
        self.last_consolidation = now;
        let report = ConsolidationReport {
            stage1_replay: Some(replay),
            stage2_connections,
            stage3_strengthened,
            stage4_pruned,
            stage5_transferred,
            dream_result,
            duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            completed_at: now,
        };
        self.consolidation_history.push(report.clone());
        if self.consolidation_history.len() > 100 {
            self.consolidation_history.remove(0);
        }
        report
    }

    pub(super) fn stage1_replay(memories: &[DreamMemory]) -> MemoryReplay {
        let mut sorted: Vec<_> = memories.iter().collect();
        sorted.sort_by_key(|m| std::cmp::Reverse(m.created_at));
        sorted.truncate(MAX_REPLAY_MEMORIES);
        sorted.sort_by_key(|m| m.created_at);

        let sequence: Vec<String> = sorted.iter().map(|m| m.id.clone()).collect();
        let mut synthetic_combinations = Vec::new();
        for (i, first) in sorted
            .iter()
            .enumerate()
            .take(sorted.len().saturating_sub(1))
        {
            if let Some(window) = sorted.get((i + 1)..sorted.len().min(i + 5)) {
                for second in window {
                    synthetic_combinations.push((first.id.clone(), second.id.clone()));
                }
            }
        }
        MemoryReplay {
            sequence,
            synthetic_combinations,
            discovered_patterns: Self::discover_replay_patterns(&sorted),
            replayed_at: Utc::now(),
        }
    }

    pub(super) fn discover_replay_patterns(memories: &[&DreamMemory]) -> Vec<Pattern> {
        let mut tag_counts: HashMap<String, usize> = HashMap::new();
        for memory in memories {
            for tag in &memory.tags {
                *tag_counts.entry(tag.clone()).or_default() += 1;
            }
        }
        let mem_count_f = usize_to_f64(memories.len());
        tag_counts
            .into_iter()
            .filter(|(_, count)| *count >= 3)
            .map(|(tag, count)| Pattern {
                id: format!("pattern-{}", Uuid::new_v4()),
                pattern_type: PatternType::Recurring,
                description: format!("Recurring theme '{tag}' across {count} memories"),
                memory_ids: memories
                    .iter()
                    .filter(|m| m.tags.contains(&tag))
                    .map(|m| m.id.clone())
                    .collect(),
                confidence: (usize_to_f64(count) / mem_count_f).min(1.0),
                discovered_at: Utc::now(),
            })
            .collect()
    }

    pub(super) fn stage2_cross_reference(
        &self,
        memories: &[DreamMemory],
        replay: &MemoryReplay,
    ) -> usize {
        let memory_map: HashMap<_, _> = memories.iter().map(|m| (m.id.as_str(), m)).collect();
        let mut connections_found = 0;
        if let Ok(mut graph) = self.connections.write() {
            for (id_a, id_b) in &replay.synthetic_combinations {
                if let (Some(&mem_a), Some(&mem_b)) =
                    (memory_map.get(id_a.as_str()), memory_map.get(id_b.as_str()))
                {
                    let similarity = calculate_memory_similarity(mem_a, mem_b);
                    if similarity >= MIN_SIMILARITY_FOR_CONNECTION {
                        graph.add_connection(
                            id_a,
                            id_b,
                            similarity,
                            ConnectionReason::CrossReference,
                        );
                        connections_found += 1;
                    }
                }
            }
        }
        connections_found
    }

    pub(super) fn stage3_strengthen(&self, replay: &MemoryReplay) -> usize {
        let mut strengthened = 0;
        if let Ok(mut graph) = self.connections.write() {
            for window in replay.sequence.windows(2) {
                if let [id_a, id_b] = window
                    && graph.strengthen_connection(id_a, id_b, 0.1)
                {
                    strengthened += 1;
                }
            }
            for pattern in &replay.discovered_patterns {
                for (i, id_i) in pattern.memory_ids.iter().enumerate() {
                    if let Some(rest) = pattern.memory_ids.get(i + 1..) {
                        for id_j in rest {
                            if graph.strengthen_connection(id_i, id_j, 0.05 * pattern.confidence) {
                                strengthened += 1;
                            }
                        }
                    }
                }
            }
        }
        strengthened
    }

    pub(super) fn stage4_prune(&self) -> usize {
        self.connections.write().map_or(0, |mut graph| {
            graph.apply_decay(CONNECTION_DECAY_FACTOR);
            graph.prune_weak(MIN_CONNECTION_STRENGTH)
        })
    }

    pub(super) fn stage5_transfer(&self, memories: &[DreamMemory]) -> Vec<String> {
        self.connections.read().map_or_else(
            |_| Vec::new(),
            |graph| {
                memories
                    .iter()
                    .filter(|m| {
                        m.access_count >= 3
                            && graph.connection_count(&m.id) >= 2
                            && graph.total_connection_strength(&m.id) >= 1.0
                    })
                    .map(|m| m.id.clone())
                    .collect()
            },
        )
    }

    pub fn set_auto_enabled(&mut self, enabled: bool) {
        self.auto_enabled = enabled;
    }
    pub fn get_history(&self) -> &[ConsolidationReport] {
        &self.consolidation_history
    }
    pub fn get_activity_stats(&self) -> ActivityStats {
        self.activity_tracker.get_stats()
    }

    pub fn time_until_next(&self) -> Duration {
        let elapsed = Utc::now() - self.last_consolidation;
        if elapsed >= self.consolidation_interval {
            Duration::zero()
        } else {
            self.consolidation_interval - elapsed
        }
    }

    pub fn dreamer(&self) -> &MemoryDreamer {
        &self.dreamer
    }

    pub fn get_connection_stats(&self) -> Option<ConnectionStats> {
        self.connections.read().ok().map(|g| g.get_stats())
    }
}
