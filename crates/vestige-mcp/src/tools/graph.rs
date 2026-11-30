//! memory_graph tool — Subgraph export with force-directed layout for visualization.
//! v1.9.0: Computes Fruchterman-Reingold layout server-side.

use std::sync::Arc;
use vestige_core::Storage;

pub fn schema() -> serde_json::Value {
    serde_json::json!({
        "type": "object",
        "properties": {
            "center_id": {
                "type": "string",
                "description": "Memory ID to center the graph on. Required if no query."
            },
            "query": {
                "type": "string",
                "description": "Search query to find center node. Used if center_id not provided."
            },
            "depth": {
                "type": "integer",
                "description": "How many hops from center to include (1-3, default: 2)",
                "default": 2,
                "minimum": 1,
                "maximum": 3
            },
            "max_nodes": {
                "type": "integer",
                "description": "Maximum number of nodes to include (default: 50)",
                "default": 50,
                "maximum": 200
            }
        }
    })
}

/// Simple Fruchterman-Reingold force-directed layout
fn fruchterman_reingold(
    node_count: usize,
    edges: &[(usize, usize, f64)],
    width: f64,
    height: f64,
    iterations: usize,
) -> Vec<(f64, f64)> {
    if node_count == 0 {
        return Vec::new();
    }
    if node_count == 1 {
        return vec![(width / 2.0, height / 2.0)];
    }

    let node_count_f64 = f64::from(u32::try_from(node_count).unwrap_or(u32::MAX));
    let iterations_f64 = f64::from(u32::try_from(iterations.max(1)).unwrap_or(u32::MAX));
    let area = width * height;
    let k = (area / node_count_f64).sqrt();

    // Initialize positions in a circle
    let mut positions: Vec<(f64, f64)> = (0..node_count)
        .map(|i| {
            let i_f64 = f64::from(u32::try_from(i).unwrap_or(u32::MAX));
            let angle = 2.0 * std::f64::consts::PI * i_f64 / node_count_f64;
            (
                width / 2.0 + (width / 3.0) * angle.cos(),
                height / 2.0 + (height / 3.0) * angle.sin(),
            )
        })
        .collect();

    let mut temperature = width / 10.0;
    let cooling = temperature / iterations_f64;

    for _ in 0..iterations {
        let mut displacements = vec![(0.0f64, 0.0f64); node_count];

        // Repulsive forces between all pairs
        for i in 0..node_count {
            let Some(&(xi, yi)) = positions.get(i) else {
                continue;
            };
            for j in (i + 1)..node_count {
                let Some(&(xj, yj)) = positions.get(j) else {
                    continue;
                };
                let dx = xi - xj;
                let dy = yi - yj;
                let dist = (dx * dx + dy * dy).sqrt().max(0.01);
                let force = k * k / dist;
                let fx = dx / dist * force;
                let fy = dy / dist * force;
                if let Some(di) = displacements.get_mut(i) {
                    di.0 += fx;
                    di.1 += fy;
                }
                if let Some(dj) = displacements.get_mut(j) {
                    dj.0 -= fx;
                    dj.1 -= fy;
                }
            }
        }

        // Attractive forces along edges
        for &(u, v, weight) in edges {
            let (Some(&(xu, yu)), Some(&(xv, yv))) = (positions.get(u), positions.get(v)) else {
                continue;
            };
            let dx = xu - xv;
            let dy = yu - yv;
            let dist = (dx * dx + dy * dy).sqrt().max(0.01);
            let force = dist * dist / k * weight;
            let fx = dx / dist * force;
            let fy = dy / dist * force;
            if let Some(du) = displacements.get_mut(u) {
                du.0 -= fx;
                du.1 -= fy;
            }
            if let Some(dv) = displacements.get_mut(v) {
                dv.0 += fx;
                dv.1 += fy;
            }
        }

        // Apply displacements with temperature limiting
        for (pos, &(dx, dy)) in positions.iter_mut().zip(displacements.iter()) {
            let dist = (dx * dx + dy * dy).sqrt().max(0.01);
            let capped = dist.min(temperature);
            pos.0 = (pos.0 + dx / dist * capped).clamp(10.0, width - 10.0);
            pos.1 = (pos.1 + dy / dist * capped).clamp(10.0, height - 10.0);
        }

        temperature -= cooling;
        if temperature < 0.1 {
            break;
        }
    }

    positions
}

/// Exact center for a Strata `memory_graph`. `query` is refused: picking a
/// center by text would be keyword or semantic search, which this log does
/// not admit.
fn strata_center(
    storage: &Arc<Storage>,
    args: Option<&serde_json::Value>,
) -> Result<String, String> {
    if let Some(id) = args
        .and_then(|a| a.get("center_id"))
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|id| !id.is_empty())
    {
        return Ok(id.to_string());
    }
    if args
        .and_then(|a| a.get("query"))
        .and_then(|v| v.as_str())
        .is_some_and(|query| !query.trim().is_empty())
    {
        return Err(
            "similarity_disabled: memory_graph: embeddings, cosine, BM25, FTS, Jaccard, and keyword or name matching are not Strata operations; pass center_id"
                .into(),
        );
    }
    let superseded = storage.superseded_node_ids().map_err(|e| e.to_string())?;
    storage
        .get_all_nodes(i32::MAX, 0)
        .map_err(|e| format!("Failed to get recent node: {e}"))?
        .into_iter()
        .find(|node| !superseded.contains(&node.id))
        .map(|node| node.id)
        .ok_or_else(|| "No memories in database".to_string())
}

#[allow(
    clippy::unused_async,
    reason = "MCP tool entrypoint keeps async signature for uniform dispatch"
)]
pub async fn execute(
    storage: &Arc<Storage>,
    args: Option<serde_json::Value>,
) -> Result<serde_json::Value, String> {
    let depth = args
        .as_ref()
        .and_then(|a| a.get("depth"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(2)
        .min(3) as u32;

    let max_nodes = args
        .as_ref()
        .and_then(|a| a.get("max_nodes"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(50)
        .min(200) as usize;

    // Determine center node. On Strata the center is an exact handle or the
    // newest live record — a query is not a search.
    let center_id = if crate::strata_memory::is_strata_backend(storage.as_ref()) {
        strata_center(storage, args.as_ref())?
    } else if let Some(id) = args
        .as_ref()
        .and_then(|a| a.get("center_id"))
        .and_then(|v| v.as_str())
    {
        id.to_string()
    } else if let Some(query) = args
        .as_ref()
        .and_then(|a| a.get("query"))
        .and_then(|v| v.as_str())
    {
        // Search for center node
        let results = storage
            .search(query, 1)
            .map_err(|e| format!("Search failed: {e}"))?;
        results
            .first()
            .map(|n| n.id.clone())
            .ok_or_else(|| "No memories found matching query".to_string())?
    } else {
        // Default: use the most recent memory
        let recent = storage
            .get_all_nodes(1, 0)
            .map_err(|e| format!("Failed to get recent node: {e}"))?;
        recent
            .first()
            .map(|n| n.id.clone())
            .ok_or_else(|| "No memories in database".to_string())?
    };

    // Get subgraph
    let (nodes, edges) = storage
        .get_memory_subgraph(&center_id, depth, max_nodes)
        .map_err(|e| format!("Failed to get subgraph: {e}"))?;

    if nodes.is_empty() || !nodes.iter().any(|n| n.id == center_id) {
        return Err(format!(
            "Memory '{center_id}' not found or has no accessible data"
        ));
    }

    // Build index map for FR layout
    let id_to_idx: std::collections::HashMap<&str, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();

    let layout_edges: Vec<(usize, usize, f64)> = edges
        .iter()
        .filter_map(|e| {
            let u = id_to_idx.get(e.source_id.as_str())?;
            let v = id_to_idx.get(e.target_id.as_str())?;
            Some((*u, *v, e.strength))
        })
        .collect();

    // Compute force-directed layout
    let positions = fruchterman_reingold(nodes.len(), &layout_edges, 800.0, 600.0, 50);

    // Build response
    let nodes_json: Vec<serde_json::Value> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| {
            let (x, y) = positions.get(i).copied().unwrap_or((400.0, 300.0));
            serde_json::json!({
                "id": n.id,
                "label": if n.content.chars().count() > 60 {
                    format!("{}...", n.content.chars().take(57).collect::<String>())
                } else {
                    n.content.clone()
                },
                "type": n.node_type,
                "retention": n.retention_strength,
                "tags": n.tags,
                "x": (x * 100.0).round() / 100.0,
                "y": (y * 100.0).round() / 100.0,
                "isCenter": n.id == center_id,
                // v2.0.5 Active Forgetting — dashboard uses these to dim suppressed nodes
                "suppression_count": n.suppression_count,
                "suppressed_at": n.suppressed_at.map(|t| t.to_rfc3339()),
            })
        })
        .collect();

    let edges_json: Vec<serde_json::Value> = edges
        .iter()
        .map(|e| {
            serde_json::json!({
                "source": e.source_id,
                "target": e.target_id,
                "weight": e.strength,
                "type": e.link_type,
            })
        })
        .collect();

    Ok(serde_json::json!({
        "nodes": nodes_json,
        "edges": edges_json,
        "center_id": center_id,
        "depth": depth,
        "nodeCount": nodes.len(),
        "edgeCount": edges.len(),
    }))
}
