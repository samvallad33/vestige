//! Memory Dreams — sleep-inspired consolidation, connection discovery, and insight synthesis.

use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::sync::{Arc, RwLock};
use std::time::Instant;

use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[path = "dreams/dreamer.rs"]
mod dreamer;
#[path = "dreams/insights.rs"]
mod insights;
#[path = "dreams/model.rs"]
mod model;
#[path = "dreams/scheduler.rs"]
mod scheduler;
pub use model::*;

const MIN_SIMILARITY_FOR_CONNECTION: f64 = 0.5;
const MAX_INSIGHTS_PER_DREAM: usize = 10;
const MIN_NOVELTY_SCORE: f64 = 0.3;
const MIN_MEMORIES_FOR_INSIGHT: usize = 2;
const DEFAULT_CONSOLIDATION_INTERVAL_HOURS: i64 = 6;
const DEFAULT_ACTIVITY_WINDOW_SECS: i64 = 300;
const MIN_IDLE_TIME_FOR_CONSOLIDATION_MINS: i64 = 30;
const MIN_BRIEF_IDLE_MINS: i64 = 5;
const CONNECTION_DECAY_FACTOR: f64 = 0.95;
const MIN_CONNECTION_STRENGTH: f64 = 0.1;
const MAX_STORED_DREAM_CONNECTIONS: usize = 200_000;
const MAX_REPLAY_MEMORIES: usize = 100;

fn usize_to_f64(n: usize) -> f64 {
    f64::from(u32::try_from(n).unwrap_or(u32::MAX))
}

/// Tracks user activity timestamps to detect low-activity periods.
#[derive(Debug, Clone)]
pub struct ActivityTracker {
    activity_log: VecDeque<DateTime<Utc>>,
    max_log_size: usize,
    activity_window: Duration,
}

impl Default for ActivityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivityTracker {
    pub fn new() -> Self {
        Self {
            activity_log: VecDeque::with_capacity(1000),
            max_log_size: 1000,
            activity_window: Duration::seconds(DEFAULT_ACTIVITY_WINDOW_SECS),
        }
    }

    pub fn record_activity(&mut self) {
        self.activity_log.push_back(Utc::now());
        while self.activity_log.len() > self.max_log_size {
            self.activity_log.pop_front();
        }
    }

    pub fn activity_rate(&self) -> f64 {
        let window_start = Utc::now() - self.activity_window;
        let recent_count = self
            .activity_log
            .iter()
            .filter(|&&t| t >= window_start)
            .count();
        let window_secs = f64::from(
            i32::try_from(
                self.activity_window
                    .num_seconds()
                    .clamp(0, i64::from(i32::MAX)),
            )
            .unwrap_or(i32::MAX),
        );
        let window_minutes = window_secs / 60.0;
        if window_minutes > 0.0 {
            usize_to_f64(recent_count) / window_minutes
        } else {
            0.0
        }
    }

    pub fn time_since_last_activity(&self) -> Option<Duration> {
        self.activity_log.back().map(|&last| Utc::now() - last)
    }

    pub fn is_idle(&self) -> bool {
        self.time_since_last_activity()
            .is_none_or(|d| d >= Duration::minutes(MIN_IDLE_TIME_FOR_CONSOLIDATION_MINS))
    }

    pub fn get_stats(&self) -> ActivityStats {
        ActivityStats {
            total_events: self.activity_log.len(),
            events_per_minute: self.activity_rate(),
            last_activity: self.activity_log.back().copied(),
            is_idle: self.is_idle(),
        }
    }
}

/// Activity rate snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ActivityStats {
    pub total_events: usize,
    pub events_per_minute: f64,
    pub last_activity: Option<DateTime<Utc>>,
    pub is_idle: bool,
}

/// Schedules and runs 5-stage sleep-inspired consolidation cycles.
#[derive(Debug)]
pub struct ConsolidationScheduler {
    last_consolidation: DateTime<Utc>,
    consolidation_interval: Duration,
    activity_tracker: ActivityTracker,
    consolidation_history: Vec<ConsolidationReport>,
    auto_enabled: bool,
    dreamer: MemoryDreamer,
    connections: Arc<RwLock<ConnectionGraph>>,
}

impl Default for ConsolidationScheduler {
    fn default() -> Self {
        Self::new()
    }
}

/// Bidirectional connection graph between memories.
#[derive(Debug, Clone, Default)]
pub struct ConnectionGraph {
    connections: HashMap<String, Vec<MemoryConnection>>,
    total_created: usize,
    total_pruned: usize,
}

/// Shared-state memory dreamer for enhanced consolidation.
#[derive(Debug, Clone)]
pub struct MemoryDreamer {
    config: DreamConfig,
    dream_history: Arc<RwLock<Vec<DreamResult>>>,
    insights: Arc<RwLock<Vec<SynthesizedInsight>>>,
    connections: Arc<RwLock<Vec<DiscoveredConnection>>>,
}

impl Default for MemoryDreamer {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryDreamer {}
