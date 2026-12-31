//! Spreading activation associative network (Collins & Loftus, 1975).

use std::collections::HashMap;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

const DEFAULT_DECAY_FACTOR: f64 = 0.7;
const MAX_ACTIVATION: f64 = 1.0;
const MIN_ACTIVATION_THRESHOLD: f64 = 0.1;

/// Associative link categories between memories.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LinkType {
    #[default]
    Semantic,
    Temporal,
    Spatial,
    Causal,
    PartOf,
    UserDefined,
}

/// Weighted directed edge connecting two nodes in the activation network.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssociationEdge {
    pub source_id: String,
    pub target_id: String,
    pub strength: f64,
    pub link_type: LinkType,
    pub created_at: DateTime<Utc>,
    pub last_activated: DateTime<Utc>,
    pub activation_count: u32,
}

impl AssociationEdge {
    pub fn new(source_id: String, target_id: String, link_type: LinkType, strength: f64) -> Self {
        let now = Utc::now();
        Self {
            source_id,
            target_id,
            strength: strength.clamp(0.0, 1.0),
            link_type,
            created_at: now,
            last_activated: now,
            activation_count: 0,
        }
    }

    pub fn reinforce(&mut self, amount: f64) {
        self.strength = (self.strength + amount).min(1.0);
        self.last_activated = Utc::now();
        self.activation_count += 1;
    }

    pub fn apply_decay(&mut self, decay_rate: f64) {
        self.strength *= decay_rate;
    }
}

/// Node in the activation network.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivationNode {
    pub id: String,
    pub activation: f64,
    pub last_activated: DateTime<Utc>,
    pub edges: Vec<String>,
}

impl ActivationNode {
    pub fn new(id: String) -> Self {
        Self {
            id,
            activation: 0.0,
            last_activated: Utc::now(),
            edges: Vec::new(),
        }
    }

    pub fn activate(&mut self, level: f64) {
        self.activation = level.clamp(0.0, MAX_ACTIVATION);
        self.last_activated = Utc::now();
    }

    pub fn add_activation(&mut self, amount: f64) {
        self.activation = (self.activation + amount).min(MAX_ACTIVATION);
        self.last_activated = Utc::now();
    }

    pub fn is_active(&self) -> bool {
        self.activation >= MIN_ACTIVATION_THRESHOLD
    }
}

/// Memory activated via spreading activation traversal.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivatedMemory {
    pub memory_id: String,
    pub activation: f64,
    pub distance: u32,
    pub path: Vec<String>,
    pub link_type: LinkType,
}

/// Direct neighbor association entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AssociatedMemory {
    pub memory_id: String,
    pub association_strength: f64,
    pub link_type: LinkType,
}

/// Configuration for spreading activation propagation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivationConfig {
    pub decay_factor: f64,
    pub max_hops: u32,
    pub min_threshold: f64,
    pub allow_cycles: bool,
}

impl Default for ActivationConfig {
    fn default() -> Self {
        Self {
            decay_factor: DEFAULT_DECAY_FACTOR,
            max_hops: 3,
            min_threshold: MIN_ACTIVATION_THRESHOLD,
            allow_cycles: false,
        }
    }
}

/// Spreading activation graph.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ActivationNetwork {
    nodes: HashMap<String, ActivationNode>,
    edges: HashMap<(String, String), AssociationEdge>,
    config: ActivationConfig,
}

impl ActivationNetwork {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_config(config: ActivationConfig) -> Self {
        Self {
            nodes: HashMap::new(),
            edges: HashMap::new(),
            config,
        }
    }

    pub fn add_node(&mut self, id: String) {
        self.nodes
            .entry(id.clone())
            .or_insert_with(|| ActivationNode::new(id));
    }

    pub fn remove_node(&mut self, id: &str) {
        self.nodes.remove(id);
        self.edges.retain(|(s, t), _| s != id && t != id);
    }

    #[allow(
        clippy::needless_pass_by_value,
        reason = "public signature preserves owned String parameters across edge and map key insertions"
    )]
    pub fn add_edge(&mut self, source: String, target: String, link_type: LinkType, strength: f64) {
        self.add_node(source.clone());
        self.add_node(target.clone());
        self.edges.insert(
            (source.clone(), target.clone()),
            AssociationEdge::new(source.clone(), target.clone(), link_type, strength),
        );
        if let Some(node) = self.nodes.get_mut(&source)
            && !node.edges.contains(&target)
        {
            node.edges.push(target);
        }
    }

    pub fn activate(&mut self, source_id: &str, initial_activation: f64) -> Vec<ActivatedMemory> {
        let mut results = Vec::new();
        let mut visited = HashMap::new();
        if let Some(node) = self.nodes.get_mut(source_id) {
            node.activate(initial_activation);
        }

        let mut queue = vec![(
            source_id.to_string(),
            initial_activation,
            0u32,
            vec![source_id.to_string()],
        )];

        while let Some((current_id, current_activation, hops, path)) = queue.pop() {
            if visited
                .get(&current_id)
                .is_some_and(|&prev| prev >= current_activation)
            {
                continue;
            }
            visited.insert(current_id.clone(), current_activation);
            if hops >= self.config.max_hops {
                continue;
            }

            let targets = self
                .nodes
                .get(&current_id)
                .map_or_else(Vec::new, |n| n.edges.clone());
            for target_id in targets {
                let Some(edge) = self.edges.get(&(current_id.clone(), target_id.clone())) else {
                    continue;
                };
                let link_type = edge.link_type;
                let propagated = current_activation * edge.strength * self.config.decay_factor;
                if propagated >= self.config.min_threshold {
                    if let Some(target_node) = self.nodes.get_mut(&target_id) {
                        target_node.add_activation(propagated);
                    }
                    let mut new_path = path.clone();
                    new_path.push(target_id.clone());
                    results.push(ActivatedMemory {
                        memory_id: target_id.clone(),
                        activation: propagated,
                        distance: hops + 1,
                        path: new_path.clone(),
                        link_type,
                    });
                    queue.push((target_id, propagated, hops + 1, new_path));
                }
            }
        }

        results.sort_by(|a, b| b.activation.total_cmp(&a.activation));
        results
    }

    pub fn get_associations(&self, memory_id: &str) -> Vec<AssociatedMemory> {
        let mut associations: Vec<_> = self
            .nodes
            .get(memory_id)
            .into_iter()
            .flat_map(|node| &node.edges)
            .filter_map(|target_id| {
                self.edges
                    .get(&(memory_id.to_string(), target_id.clone()))
                    .map(|edge| AssociatedMemory {
                        memory_id: target_id.clone(),
                        association_strength: edge.strength,
                        link_type: edge.link_type,
                    })
            })
            .collect();
        associations.sort_by(|a, b| b.association_strength.total_cmp(&a.association_strength));
        associations
    }

    pub fn reinforce_edge(&mut self, source: &str, target: &str, amount: f64) {
        if let Some(edge) = self
            .edges
            .get_mut(&(source.to_string(), target.to_string()))
        {
            edge.reinforce(amount);
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }
    pub fn edge_count(&self) -> usize {
        self.edges.len()
    }

    pub fn clear_activations(&mut self) {
        for node in self.nodes.values_mut() {
            node.activation = 0.0;
        }
    }
}
