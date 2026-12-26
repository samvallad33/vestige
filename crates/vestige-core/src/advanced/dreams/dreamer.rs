use super::{
    Arc, DiscoveredConnection, DiscoveredConnectionType, DreamConfig, DreamMemory, DreamResult,
    DreamStats, Future, InsightType, Instant, MemoryDreamer, RwLock, SynthesizedInsight, Utc,
    calculate_memory_similarity,
};

impl MemoryDreamer {
    pub fn new() -> Self {
        Self::with_config(DreamConfig::default())
    }

    pub fn with_config(config: DreamConfig) -> Self {
        Self {
            config,
            dream_history: Arc::new(RwLock::new(Vec::new())),
            insights: Arc::new(RwLock::new(Vec::new())),
            connections: Arc::new(RwLock::new(Vec::new())),
        }
    }

    pub async fn dream(&self, memories: &[DreamMemory]) -> DreamResult {
        self.dream_with_connections(memories).await.0
    }

    pub async fn dream_with_config(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> DreamResult {
        self.dream_with_config_and_connections(memories, config)
            .await
            .0
    }

    pub fn dream_with_connections(
        &self,
        memories: &[DreamMemory],
    ) -> impl Future<Output = (DreamResult, Vec<DiscoveredConnection>)> {
        std::future::ready(self.run_dream(memories, &self.config))
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public signature takes owned DreamConfig to match blocking sibling"
    )]
    pub fn dream_with_config_and_connections(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> impl Future<Output = (DreamResult, Vec<DiscoveredConnection>)> {
        std::future::ready(self.run_dream(memories, &config))
    }

    pub fn dream_with_connections_blocking(
        &self,
        memories: &[DreamMemory],
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        self.run_dream(memories, &self.config)
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public blocking twin matches async signature taking owned DreamConfig"
    )]
    pub fn dream_with_config_and_connections_blocking(
        &self,
        memories: &[DreamMemory],
        config: DreamConfig,
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        self.run_dream(memories, &config)
    }

    pub(super) fn run_dream(
        &self,
        memories: &[DreamMemory],
        config: &DreamConfig,
    ) -> (DreamResult, Vec<DiscoveredConnection>) {
        let start = Instant::now();
        let mut stats = DreamStats::default();
        let working_memories: Vec<_> = memories
            .iter()
            .filter(|m| {
                config.focus_tags.is_empty() || m.tags.iter().any(|t| config.focus_tags.contains(t))
            })
            .take(config.max_memories_per_dream)
            .collect();
        stats.memories_analyzed = working_memories.len();

        let new_connections =
            Self::discover_connections(&working_memories, &mut stats, config.min_similarity);
        let clusters = Self::find_clusters(&new_connections);
        stats.clusters_found = clusters.len();
        let insights = Self::generate_insights(&working_memories, &clusters, &mut stats, config);

        let memories_strengthened = if config.enable_strengthening {
            Self::identify_memories_to_strengthen(&new_connections)
        } else {
            0
        };
        let memories_compressed = if config.enable_compression {
            Self::identify_compression_candidates(&working_memories)
        } else {
            0
        };

        self.store_connections(&new_connections);
        self.store_insights(&insights);

        let result = DreamResult {
            new_connections_found: new_connections.len(),
            memories_strengthened,
            memories_compressed,
            insights_generated: insights,
            duration_ms: u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX),
            dreamed_at: Utc::now(),
            stats,
        };
        if let Ok(mut history) = self.dream_history.write() {
            history.push(result.clone());
            if history.len() > 100 {
                history.remove(0);
            }
        }
        (result, new_connections)
    }

    pub fn synthesize_insights(&self, memories: &[DreamMemory]) -> Vec<SynthesizedInsight> {
        let mut stats = DreamStats::default();
        let refs: Vec<_> = memories.iter().collect();
        let connections = Self::discover_connections(&refs, &mut stats, self.config.min_similarity);
        let clusters = Self::find_clusters(&connections);
        Self::generate_insights(&refs, &clusters, &mut stats, &self.config)
    }

    pub fn get_insights(&self) -> Vec<SynthesizedInsight> {
        self.insights
            .read()
            .map_or_else(|_| Vec::new(), |i| i.clone())
    }

    pub fn get_insights_by_type(&self, insight_type: &InsightType) -> Vec<SynthesizedInsight> {
        self.insights.read().map_or_else(
            |_| Vec::new(),
            |insights| {
                insights
                    .iter()
                    .filter(|i| {
                        std::mem::discriminant(&i.insight_type)
                            == std::mem::discriminant(insight_type)
                    })
                    .cloned()
                    .collect()
            },
        )
    }

    pub fn get_dream_history(&self) -> Vec<DreamResult> {
        self.dream_history
            .read()
            .map_or_else(|_| Vec::new(), |h| h.clone())
    }

    pub fn get_connections(&self) -> Vec<DiscoveredConnection> {
        self.connections
            .read()
            .map_or_else(|_| Vec::new(), |c| c.clone())
    }

    pub(super) fn discover_connections(
        memories: &[&DreamMemory],
        stats: &mut DreamStats,
        min_similarity: f64,
    ) -> Vec<DiscoveredConnection> {
        let mut connections = Vec::new();
        for (i, mem_a) in memories.iter().enumerate() {
            if let Some(rest) = memories.get(i + 1..) {
                for mem_b in rest {
                    stats.connections_evaluated += 1;
                    let similarity = calculate_memory_similarity(mem_a, mem_b);
                    if similarity >= min_similarity {
                        let connection_type =
                            Self::determine_connection_type(mem_a, mem_b, similarity);
                        let reasoning =
                            Self::generate_connection_reasoning(mem_a, mem_b, &connection_type);
                        connections.push(DiscoveredConnection {
                            from_id: mem_a.id.clone(),
                            to_id: mem_b.id.clone(),
                            similarity,
                            connection_type,
                            reasoning,
                            discovered_at: Utc::now(),
                        });
                    }
                }
            }
        }
        connections
    }

    pub(super) fn determine_connection_type(
        a: &DreamMemory,
        b: &DreamMemory,
        similarity: f64,
    ) -> DiscoveredConnectionType {
        if a.tags.iter().filter(|t| b.tags.contains(t)).count() >= 2 {
            DiscoveredConnectionType::SharedConcept
        } else if (a.created_at - b.created_at).num_hours().abs() <= 24 && similarity > 0.6 {
            DiscoveredConnectionType::Temporal
        } else if similarity > 0.8 {
            DiscoveredConnectionType::Semantic
        } else {
            DiscoveredConnectionType::Complementary
        }
    }
}
