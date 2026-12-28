use super::{
    DateTime, DiscoveredConnection, DiscoveredConnectionType, DreamConfig, DreamMemory, DreamStats,
    Duration, HashMap, HashSet, InsightType, MAX_STORED_DREAM_CONNECTIONS,
    MIN_MEMORIES_FOR_INSIGHT, MemoryDreamer, SynthesizedInsight, Utc, Uuid, content_words,
    tag_similarity, usize_to_f64,
};

impl MemoryDreamer {
    pub(super) fn generate_connection_reasoning(
        a: &DreamMemory,
        b: &DreamMemory,
        conn_type: &DiscoveredConnectionType,
    ) -> String {
        match conn_type {
            DiscoveredConnectionType::Semantic => format!(
                "High semantic similarity between '{}...' and '{}...'",
                truncate(&a.content, 30),
                truncate(&b.content, 30)
            ),
            DiscoveredConnectionType::SharedConcept => {
                let shared: Vec<_> = a.tags.iter().filter(|t| b.tags.contains(t)).collect();
                format!("Shared concepts: {shared:?}")
            }
            DiscoveredConnectionType::Temporal => "Created within close time proximity".to_string(),
            DiscoveredConnectionType::Complementary => {
                "Memories provide complementary information".to_string()
            }
            DiscoveredConnectionType::CausalChain => {
                "Potential cause-effect relationship".to_string()
            }
        }
    }

    pub(super) fn find_clusters(connections: &[DiscoveredConnection]) -> Vec<Vec<String>> {
        let mut clusters: Vec<HashSet<String>> = Vec::new();
        for conn in connections {
            let found_idx = clusters
                .iter()
                .position(|c| c.contains(&conn.from_id) || c.contains(&conn.to_id));
            if let Some(cluster) = found_idx.and_then(|i| clusters.get_mut(i)) {
                cluster.insert(conn.from_id.clone());
                cluster.insert(conn.to_id.clone());
            } else {
                clusters.push(HashSet::from([conn.from_id.clone(), conn.to_id.clone()]));
            }
        }

        let mut merged = true;
        while merged {
            merged = false;
            for i in 0..clusters.len() {
                let (head, tail) = clusters.split_at_mut(i + 1);
                let Some(left) = head.get_mut(i) else { break };
                for right in tail {
                    if !left.is_disjoint(right) {
                        left.extend(std::mem::take(right));
                        merged = true;
                        break;
                    }
                }
                if merged {
                    clusters.retain(|c| !c.is_empty());
                    break;
                }
            }
        }

        clusters
            .into_iter()
            .filter(|c| c.len() >= MIN_MEMORIES_FOR_INSIGHT)
            .map(|c| c.into_iter().collect())
            .collect()
    }

    pub(super) fn generate_insights(
        memories: &[&DreamMemory],
        clusters: &[Vec<String>],
        stats: &mut DreamStats,
        config: &DreamConfig,
    ) -> Vec<SynthesizedInsight> {
        let mut insights = Vec::new();
        let memory_map: HashMap<_, _> = memories.iter().map(|m| (&m.id, *m)).collect();

        for cluster in clusters {
            stats.candidates_considered += 1;
            let cluster_memories: Vec<_> = cluster
                .iter()
                .filter_map(|id| memory_map.get(&id).copied())
                .collect();
            if cluster_memories.len() < MIN_MEMORIES_FOR_INSIGHT {
                continue;
            }
            if let Some(insight) = Self::generate_insight_from_cluster(&cluster_memories)
                && insight.novelty_score >= config.min_novelty
            {
                insights.push(insight);
            }
            if insights.len() >= config.max_insights {
                break;
            }
        }
        insights
    }

    pub(super) fn generate_insight_from_cluster(
        memories: &[&DreamMemory],
    ) -> Option<SynthesizedInsight> {
        if memories.is_empty() {
            return None;
        }
        let all_tags: HashSet<_> = memories
            .iter()
            .flat_map(|m| m.tags.iter().cloned())
            .collect();
        let common_tags: Vec<_> = all_tags
            .into_iter()
            .filter(|t| memories.iter().filter(|m| m.tags.contains(t)).count() > memories.len() / 2)
            .collect();

        let (insight_text, insight_type) = Self::synthesize_insight_text(memories, &common_tags);
        let novelty_score = Self::calculate_novelty(&insight_text, memories);
        let confidence = Self::calculate_insight_confidence(memories);

        Some(SynthesizedInsight {
            id: format!("insight-{}", Uuid::new_v4()),
            insight: insight_text,
            source_memories: memories.iter().map(|m| m.id.clone()).collect(),
            confidence,
            novelty_score,
            insight_type,
            generated_at: Utc::now(),
            tags: common_tags,
        })
    }

    pub(super) fn synthesize_insight_text(
        memories: &[&DreamMemory],
        common_tags: &[String],
    ) -> (String, InsightType) {
        let time_span_days = memories
            .iter()
            .map(|m| m.created_at)
            .fold(None::<(DateTime<Utc>, DateTime<Utc>)>, |acc, t| match acc {
                None => Some((t, t)),
                Some((lo, hi)) => Some((lo.min(t), hi.max(t))),
            })
            .map_or(0, |(lo, hi)| (hi - lo).num_days());

        let topic = common_tags.first().map_or("topic", String::as_str);
        let len = memories.len();
        if time_span_days > 30 {
            (
                format!(
                    "Pattern observed over {time_span_days} days in '{topic}': recurring theme across {len} related memories"
                ),
                InsightType::TemporalTrend,
            )
        } else if common_tags.len() >= 2 {
            let tag_a = common_tags.first().map_or("A", String::as_str);
            let tag_b = common_tags.get(1).map_or("B", String::as_str);
            (
                format!("Connection between '{tag_a}' and '{tag_b}' found across {len} memories"),
                InsightType::HiddenConnection,
            )
        } else if len >= 3 {
            (
                format!(
                    "Recurring pattern in '{topic}': {len} instances identified with common characteristics"
                ),
                InsightType::RecurringPattern,
            )
        } else {
            (
                format!(
                    "Synthesis: {len} related memories about '{topic}' suggest broader understanding"
                ),
                InsightType::Synthesis,
            )
        }
    }

    pub(super) fn calculate_novelty(insight: &str, source_memories: &[&DreamMemory]) -> f64 {
        let insight_words = content_words(insight);
        if insight_words.is_empty() {
            return 0.3;
        }
        let source_words: HashSet<_> = source_memories
            .iter()
            .flat_map(|m| m.content.split_whitespace())
            .map(str::to_lowercase)
            .filter(|w| w.len() > 3)
            .collect();

        let novel_f = usize_to_f64(insight_words.difference(&source_words).count());
        let word_novelty = (novel_f / usize_to_f64(insight_words.len())) * 0.5;
        let source_bonus = ((usize_to_f64(source_memories.len()) - 2.0) * 0.1).clamp(0.0, 0.3);
        (word_novelty + source_bonus + 0.2).min(1.0)
    }

    pub(super) fn calculate_insight_confidence(memories: &[&DreamMemory]) -> f64 {
        let count_f = usize_to_f64(memories.len());
        let count_factor = (count_f / 5.0).min(1.0) * 0.4;
        let avg_access = memories
            .iter()
            .map(|m| f64::from(m.access_count))
            .sum::<f64>()
            / count_f;
        let access_factor = (avg_access / 10.0).min(1.0) * 0.3;
        let tag_factor = Self::average_tag_overlap(memories) * 0.3;
        (count_factor + access_factor + tag_factor).min(0.95)
    }

    pub(super) fn average_tag_overlap(memories: &[&DreamMemory]) -> f64 {
        if memories.len() < 2 {
            return 0.0;
        }
        let mut total_overlap = 0.0;
        let mut comparisons = 0u32;
        for (i, mem_a) in memories.iter().enumerate() {
            if let Some(rest) = memories.get(i + 1..) {
                for mem_b in rest {
                    total_overlap += tag_similarity(&mem_a.tags, &mem_b.tags);
                    comparisons += 1;
                }
            }
        }
        if comparisons == 0 {
            0.0
        } else {
            total_overlap / f64::from(comparisons)
        }
    }

    pub(super) fn identify_memories_to_strengthen(connections: &[DiscoveredConnection]) -> usize {
        let mut counts: HashMap<&str, usize> = HashMap::new();
        for conn in connections {
            *counts.entry(&conn.from_id).or_default() += 1;
            *counts.entry(&conn.to_id).or_default() += 1;
        }
        if counts.is_empty() {
            return 0;
        }
        let avg = usize_to_f64(counts.values().sum()) / usize_to_f64(counts.len());
        counts.values().filter(|&&c| usize_to_f64(c) > avg).count()
    }

    pub(super) fn identify_compression_candidates(memories: &[&DreamMemory]) -> usize {
        let old_threshold = Utc::now() - Duration::days(60);
        memories
            .iter()
            .filter(|m| m.created_at < old_threshold && m.access_count < 3)
            .count()
            / 3
    }

    pub(super) fn store_connections(&self, connections: &[DiscoveredConnection]) {
        if let Ok(mut stored) = self.connections.write() {
            stored.extend(connections.iter().cloned());
            if stored.len() > MAX_STORED_DREAM_CONNECTIONS {
                let now = Utc::now();
                stored.sort_unstable_by(|a, b| {
                    let score = |c: &DiscoveredConnection| -> f64 {
                        let secs = now
                            .signed_duration_since(c.discovered_at)
                            .num_seconds()
                            .clamp(0, i64::from(i32::MAX));
                        let age_days =
                            f64::from(i32::try_from(secs).unwrap_or(i32::MAX)) / 86_400.0;
                        c.similarity * 0.6 + (0.5_f64).powf(age_days / 7.0) * 0.4
                    };
                    score(b).total_cmp(&score(a))
                });
                stored.truncate(MAX_STORED_DREAM_CONNECTIONS);
            }
        }
    }

    pub(super) fn store_insights(&self, insights: &[SynthesizedInsight]) {
        if let Ok(mut stored) = self.insights.write() {
            stored.extend(insights.iter().cloned());
            let len = stored.len();
            if len > 500 {
                stored.drain(0..(len - 500));
            }
        }
    }
}

pub(super) fn truncate(s: &str, max_len: usize) -> &str {
    s.get(..s.floor_char_boundary(max_len)).unwrap_or(s)
}
