//! # plato-fleet-graph
//!
//! In-memory directed graph for fleet topology: hop and weighted shortest
//! paths, weakly connected components, centrality and PageRank.
//!
//! # Example
//!
//! ```
//! use plato_fleet_graph::{FleetGraph, GraphError, NodeType};
//!
//! fn main() -> Result<(), GraphError> {
//!     let mut g = FleetGraph::new();
//!     for id in ["a", "b", "c"] {
//!         g.add_node(id, id, NodeType::Agent, 1.0, Default::default())?;
//!     }
//!     g.add_edge("a", "b", 1.0, "depends_on")?;
//!     g.add_edge("b", "c", 1.0, "depends_on")?;
//!     assert_eq!(g.shortest_path("a", "c").map(|p| p.hops), Some(2));
//!     assert_eq!(g.centrality("b").map(|c| c.betweenness), Some(0.5));
//!     Ok(())
//! }
//! ```
//!

use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};

/// Largest edge weight accepted, so that path sums cannot overflow.
pub const MAX_WEIGHT: f64 = 1e100;
/// Most PageRank iterations accepted.
pub const MAX_ITERATIONS: usize = 10_000;

/// Input the graph refuses.
#[derive(Debug, Clone, PartialEq)]
pub enum GraphError {
    /// An edge names a node that was not added.
    UnknownNode(String),
    /// A weight is NaN, infinite, or (for edges) negative or above `MAX_WEIGHT`.
    BadWeight,
    /// Damping outside 0..=1, or too many iterations.
    BadParameter,
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownNode(id) => write!(f, "unknown node: {id}"),
            Self::BadWeight => write!(f, "unusable weight"),
            Self::BadParameter => write!(f, "unusable damping or iteration count"),
        }
    }
}

impl std::error::Error for GraphError {}

/// A node in the fleet graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Node {
    pub id: String,
    pub label: String,
    pub node_type: NodeType,
    pub weight: f64,
    pub metadata: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum NodeType {
    Agent,
    Room,
    Crate,
    Repo,
    Service,
}

/// An edge in the fleet graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    pub source: String,
    pub target: String,
    pub weight: f64,
    pub edge_type: String,
}

/// Centrality metrics for a node.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Centrality {
    pub degree: usize,
    pub in_degree: usize,
    pub out_degree: usize,
    pub betweenness: f64,
    pub closeness: f64,
    pub pagerank: f64,
}

/// A path between two nodes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPath {
    pub nodes: Vec<String>,
    pub edges: Vec<String>,
    pub total_weight: f64,
    pub hops: usize,
}

/// A connected component.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Component {
    pub id: usize,
    pub nodes: Vec<String>,
    pub size: usize,
}

/// Graph engine.
pub struct FleetGraph {
    nodes: HashMap<String, Node>,
    adjacency: HashMap<String, Vec<Edge>>, // node → outgoing edges
    reverse_adj: HashMap<String, Vec<Edge>>, // node → incoming edges
    edge_count: usize,
}

impl FleetGraph {
    pub fn new() -> Self {
        Self {
            nodes: HashMap::new(),
            adjacency: HashMap::new(),
            reverse_adj: HashMap::new(),
            edge_count: 0,
        }
    }

    /// Add a node, or replace the data of an existing one (its edges stay).
    pub fn add_node(
        &mut self,
        id: &str,
        label: &str,
        node_type: NodeType,
        weight: f64,
        metadata: HashMap<String, String>,
    ) -> Result<(), GraphError> {
        if !weight.is_finite() {
            return Err(GraphError::BadWeight);
        }
        self.nodes.insert(
            id.to_string(),
            Node {
                id: id.to_string(),
                label: label.to_string(),
                node_type,
                weight,
                metadata,
            },
        );
        self.adjacency.entry(id.to_string()).or_default();
        self.reverse_adj.entry(id.to_string()).or_default();
        Ok(())
    }

    /// Add a directed edge between two nodes already in the graph.
    pub fn add_edge(
        &mut self,
        source: &str,
        target: &str,
        weight: f64,
        edge_type: &str,
    ) -> Result<(), GraphError> {
        for id in [source, target] {
            if !self.nodes.contains_key(id) {
                return Err(GraphError::UnknownNode(id.to_string()));
            }
        }
        if !(0.0..=MAX_WEIGHT).contains(&weight) {
            return Err(GraphError::BadWeight);
        }
        let edge = Edge {
            source: source.to_string(),
            target: target.to_string(),
            weight,
            edge_type: edge_type.to_string(),
        };
        self.adjacency
            .entry(source.to_string())
            .or_default()
            .push(edge.clone());
        self.reverse_adj
            .entry(target.to_string())
            .or_default()
            .push(edge);
        self.edge_count += 1;
        Ok(())
    }

    /// Get neighbors (outgoing).
    pub fn neighbors(&self, node_id: &str) -> Vec<String> {
        self.adjacency
            .get(node_id)
            .map(|edges| edges.iter().map(|e| e.target.clone()).collect())
            .unwrap_or_default()
    }

    /// Get incoming neighbors.
    pub fn predecessors(&self, node_id: &str) -> Vec<String> {
        self.reverse_adj
            .get(node_id)
            .map(|edges| edges.iter().map(|e| e.source.clone()).collect())
            .unwrap_or_default()
    }

    /// Path with the fewest hops (BFS). `total_weight` is the weight of that
    /// path, which need not be the lightest one; see `dijkstra`.
    pub fn shortest_path(&self, source: &str, target: &str) -> Option<GraphPath> {
        if !self.nodes.contains_key(source) || !self.nodes.contains_key(target) {
            return None;
        }
        let mut came_by: HashMap<&str, &Edge> = HashMap::new();
        let mut queue = VecDeque::from([source]);
        while let Some(current) = queue.pop_front() {
            if current == target {
                break;
            }
            for edge in self.adjacency.get(current).into_iter().flatten() {
                if edge.target != source && !came_by.contains_key(edge.target.as_str()) {
                    came_by.insert(&edge.target, edge);
                    queue.push_back(&edge.target);
                }
            }
        }
        let mut nodes = vec![target.to_string()];
        let mut edges = Vec::new();
        let mut total_weight = 0.0;
        let mut current = target;
        while current != source {
            let edge = *came_by.get(current)?;
            edges.push(format!("{}→{}", edge.source, edge.target));
            nodes.push(edge.source.clone());
            total_weight += edge.weight;
            current = &edge.source;
        }
        nodes.reverse();
        edges.reverse();
        Some(GraphPath {
            hops: edges.len(),
            nodes,
            edges,
            total_weight,
        })
    }

    /// Lightest paths from one source (Dijkstra). Empty if the source is unknown.
    pub fn dijkstra(&self, source: &str) -> HashMap<String, (f64, Vec<String>)> {
        use std::cmp::Ordering;
        use std::collections::BinaryHeap;

        #[derive(PartialEq)]
        struct MinDist(f64, String);

        impl Eq for MinDist {}

        impl Ord for MinDist {
            fn cmp(&self, other: &Self) -> Ordering {
                other.0.partial_cmp(&self.0).unwrap_or(Ordering::Equal)
            }
        }
        impl PartialOrd for MinDist {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        let mut dist: HashMap<String, f64> = HashMap::new();
        let mut prev: HashMap<String, String> = HashMap::new();
        let mut heap = BinaryHeap::new();
        if !self.nodes.contains_key(source) {
            return HashMap::new();
        }

        dist.insert(source.to_string(), 0.0);
        heap.push(MinDist(0.0, source.to_string()));

        while let Some(MinDist(d, u)) = heap.pop() {
            if d > *dist.get(&u).unwrap_or(&f64::INFINITY) {
                continue;
            }
            for edge in self.adjacency.get(&u).map(Vec::as_slice).unwrap_or(&[]) {
                let new_dist = d + edge.weight;
                if new_dist < *dist.get(&edge.target).unwrap_or(&f64::INFINITY) {
                    dist.insert(edge.target.clone(), new_dist);
                    prev.insert(edge.target.clone(), u.clone());
                    heap.push(MinDist(new_dist, edge.target.clone()));
                }
            }
        }

        // Reconstruct paths
        let mut results = HashMap::new();
        for node in dist.keys() {
            let mut path = vec![node.clone()];
            let mut current = node.clone();
            while let Some(p) = prev.get(&current) {
                path.push(p.clone());
                current = p.clone();
            }
            path.reverse();
            results.insert(node.clone(), (*dist.get(node).unwrap(), path));
        }
        results
    }

    /// Connected components (undirected view).
    pub fn components(&self) -> Vec<Component> {
        let mut visited: HashSet<String> = HashSet::new();
        let mut components = Vec::new();
        let mut comp_id = 0;

        let mut ids: Vec<&String> = self.nodes.keys().collect();
        ids.sort();
        for node_id in ids {
            if visited.contains(node_id) {
                continue;
            }
            let mut component = Vec::new();
            let mut queue = VecDeque::new();
            queue.push_back(node_id.clone());
            visited.insert(node_id.clone());

            while let Some(current) = queue.pop_front() {
                component.push(current.clone());
                for neighbor in self.neighbors(&current) {
                    if !visited.contains(&neighbor) {
                        visited.insert(neighbor.clone());
                        queue.push_back(neighbor);
                    }
                }
                for neighbor in self.predecessors(&current) {
                    if !visited.contains(&neighbor) {
                        visited.insert(neighbor.clone());
                        queue.push_back(neighbor);
                    }
                }
            }
            components.push(Component {
                id: comp_id,
                size: component.len(),
                nodes: {
                    component.sort();
                    component
                },
            });
            comp_id += 1;
        }
        components.sort_by_key(|c| std::cmp::Reverse(c.size));
        components
    }

    /// Degree, betweenness, closeness and PageRank of one node. `None` if the
    /// node is unknown. Costs a search from every node, O(V·E).
    ///
    /// Betweenness and closeness follow edge direction and count hops, not
    /// weights. Betweenness is normalised by (n-1)(n-2). Closeness is the
    /// Wasserman-Faust form over the nodes reachable from this one.
    /// PageRank uses damping 0.85 and 100 iterations.
    pub fn centrality(&self, node_id: &str) -> Option<Centrality> {
        self.nodes.get(node_id)?;
        let out = self.adjacency.get(node_id).map_or(0, Vec::len);
        let inn = self.reverse_adj.get(node_id).map_or(0, Vec::len);
        let n = self.nodes.len();

        let mut ids: Vec<&str> = self.nodes.keys().map(String::as_str).collect();
        ids.sort_unstable();
        let index: HashMap<&str, usize> = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let next: Vec<Vec<usize>> = ids
            .iter()
            .map(|&id| {
                let mut targets: Vec<usize> = self
                    .adjacency
                    .get(id)
                    .into_iter()
                    .flatten()
                    .map(|e| index[e.target.as_str()])
                    .collect();
                targets.sort_unstable();
                targets.dedup();
                targets
            })
            .collect();
        let me = index[node_id];

        // Brandes' algorithm
        let mut between = 0.0;
        let mut closeness = 0.0;
        for s in 0..n {
            let mut dist = vec![usize::MAX; n];
            let mut paths = vec![0.0_f64; n];
            let mut order = vec![s];
            dist[s] = 0;
            paths[s] = 1.0;
            let mut head = 0;
            while head < order.len() {
                let v = order[head];
                head += 1;
                for &w in &next[v] {
                    if dist[w] == usize::MAX {
                        dist[w] = dist[v] + 1;
                        order.push(w);
                    }
                    if dist[w] == dist[v] + 1 {
                        paths[w] += paths[v];
                    }
                }
            }
            if s == me {
                let reached = (order.len() - 1) as f64;
                let total: usize = order.iter().map(|&v| dist[v]).sum();
                if total > 0 {
                    closeness = reached / total as f64 * reached / (n - 1) as f64;
                }
                continue;
            }
            let mut dependency = vec![0.0_f64; n];
            for &v in order.iter().rev() {
                for &w in &next[v] {
                    if dist[w] == dist[v] + 1 {
                        dependency[v] += paths[v] / paths[w] * (1.0 + dependency[w]);
                    }
                }
            }
            between += dependency[me];
        }
        let betweenness = if n > 2 {
            between / ((n - 1) as f64 * (n - 2) as f64)
        } else {
            0.0
        };
        let pagerank = self.pagerank(100, 0.85).ok()?[node_id];
        Some(Centrality {
            degree: out + inn,
            in_degree: inn,
            out_degree: out,
            betweenness,
            closeness,
            pagerank,
        })
    }

    /// PageRank (simplified power iteration).
    pub fn pagerank(
        &self,
        iterations: usize,
        damping: f64,
    ) -> Result<HashMap<String, f64>, GraphError> {
        if iterations > MAX_ITERATIONS || !(0.0..=1.0).contains(&damping) {
            return Err(GraphError::BadParameter);
        }
        let n = self.nodes.len() as f64;
        if n == 0.0 {
            return Ok(HashMap::new());
        }

        let mut rank: HashMap<String, f64> =
            self.nodes.keys().map(|k| (k.clone(), 1.0 / n)).collect();

        for _ in 0..iterations {
            // Every registered node keeps a slot, so nodes without incoming
            // edges are not dropped from the ranking.
            let mut new_rank: HashMap<String, f64> =
                self.nodes.keys().map(|k| (k.clone(), 0.0)).collect();

            // Dangling nodes (no outgoing edges) leak their rank evenly
            // across the whole graph.
            let dangling_mass: f64 = self
                .nodes
                .keys()
                .filter(|id| self.adjacency.get(*id).is_none_or(|edges| edges.is_empty()))
                .map(|id| rank.get(id).copied().unwrap_or(0.0))
                .sum();

            for node_id in self.nodes.keys() {
                let out_edges = self
                    .adjacency
                    .get(node_id)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if out_edges.is_empty() {
                    continue;
                }
                let share = rank.get(node_id).copied().unwrap_or(0.0) / out_edges.len() as f64;
                for edge in out_edges {
                    if let Some(slot) = new_rank.get_mut(&edge.target) {
                        *slot += share;
                    }
                }
            }
            for v in new_rank.values_mut() {
                *v = damping * (*v + dangling_mass / n) + (1.0 - damping) / n;
            }
            rank = new_rank;
        }
        Ok(rank)
    }

    /// Nodes by type.
    pub fn nodes_by_type(&self, node_type: &NodeType) -> Vec<&Node> {
        self.nodes
            .values()
            .filter(|n| &n.node_type == node_type)
            .collect()
    }

    /// Subgraph induced by a set of nodes.
    pub fn subgraph(&self, node_ids: &HashSet<String>) -> FleetGraph {
        let mut sub = FleetGraph::new();
        for id in node_ids {
            if let Some(node) = self.nodes.get(id) {
                sub.nodes.insert(id.clone(), node.clone());
                sub.adjacency.entry(id.clone()).or_default();
                sub.reverse_adj.entry(id.clone()).or_default();
            }
        }
        for id in node_ids {
            if let Some(edges) = self.adjacency.get(id) {
                for edge in edges {
                    if node_ids.contains(&edge.target) {
                        sub.adjacency
                            .entry(id.clone())
                            .or_default()
                            .push(edge.clone());
                        sub.reverse_adj
                            .entry(edge.target.clone())
                            .or_default()
                            .push(edge.clone());
                        sub.edge_count += 1;
                    }
                }
            }
        }
        sub
    }

    pub fn stats(&self) -> GraphStats {
        let components = self.components();
        let mut degree_sum = 0;
        let mut max_degree = 0;
        for node_id in self.nodes.keys() {
            let degree = self.adjacency.get(node_id).map_or(0, Vec::len)
                + self.reverse_adj.get(node_id).map_or(0, Vec::len);
            degree_sum += degree;
            max_degree = max_degree.max(degree);
        }
        GraphStats {
            nodes: self.nodes.len(),
            edges: self.edge_count,
            components: components.len(),
            largest_component: components.first().map(|c| c.size).unwrap_or(0),
            avg_degree: if self.nodes.is_empty() {
                0.0
            } else {
                degree_sum as f64 / self.nodes.len() as f64
            },
            max_degree,
        }
    }
}

impl Default for FleetGraph {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphStats {
    pub nodes: usize,
    pub edges: usize,
    pub components: usize,
    pub largest_component: usize,
    pub avg_degree: f64,
    pub max_degree: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup_graph() -> FleetGraph {
        let mut g = FleetGraph::new();
        g.add_node("a", "Agent A", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        g.add_node("b", "Agent B", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        g.add_node("c", "Room C", NodeType::Room, 1.0, HashMap::new())
            .unwrap();
        g.add_node("d", "Crate D", NodeType::Crate, 1.0, HashMap::new())
            .unwrap();
        g.add_edge("a", "b", 1.0, "communicates").unwrap();
        g.add_edge("b", "c", 1.0, "belongs_to").unwrap();
        g.add_edge("c", "d", 1.0, "contains").unwrap();
        g.add_edge("a", "c", 1.0, "belongs_to").unwrap();
        g
    }

    #[test]
    fn test_neighbors() {
        let g = setup_graph();
        let neighbors = g.neighbors("a");
        assert!(neighbors.contains(&"b".to_string()));
        assert!(neighbors.contains(&"c".to_string()));
    }

    #[test]
    fn test_shortest_path() {
        let g = setup_graph();
        let path = g.shortest_path("a", "d").unwrap();
        assert_eq!(path.hops, 2);
    }

    #[test]
    fn test_components() {
        let g = setup_graph();
        let components = g.components();
        assert_eq!(components.len(), 1);
        assert_eq!(components[0].size, 4);
    }

    #[test]
    fn test_centrality() {
        let g = setup_graph();
        let c = g.centrality("c").unwrap();
        assert!(c.in_degree >= 2);
    }

    #[test]
    fn test_pagerank() {
        let g = setup_graph();
        let pr = g.pagerank(20, 0.85).unwrap();
        assert!(pr.len() == 4);
        // Node c (hub) should have highest PageRank
        let c_rank = pr.get("c").unwrap();
        assert!(*c_rank > 0.0);
    }

    #[test]
    fn test_subgraph() {
        let g = setup_graph();
        let ids = HashSet::from(["a".to_string(), "b".to_string()]);
        let sub = g.subgraph(&ids);
        assert_eq!(sub.nodes.len(), 2);
    }

    #[test]
    fn test_pagerank_keeps_every_node_and_sums_to_one() {
        let g = setup_graph();
        let pr = g.pagerank(20, 0.85).unwrap();
        assert_eq!(pr.len(), 4);
        let total: f64 = pr.values().sum();
        assert!(
            (total - 1.0).abs() < 1e-9,
            "pagerank should sum to 1, got {total}"
        );
    }

    #[test]
    fn test_pagerank_isolated_node_keeps_positive_rank() {
        let mut g = FleetGraph::new();
        g.add_node("solo", "Solo", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        let pr = g.pagerank(5, 0.85).unwrap();
        assert!(pr.contains_key("solo"));
        assert!(pr["solo"] > 0.0);
    }

    #[test]
    fn test_predecessors() {
        let g = setup_graph();
        assert_eq!(g.predecessors("c"), vec!["b".to_string(), "a".to_string()]);
        assert!(g.predecessors("a").is_empty());
    }

    #[test]
    fn test_shortest_path_returns_none_when_unreachable() {
        let g = setup_graph();
        assert!(g.shortest_path("d", "a").is_none());
    }

    #[test]
    fn test_shortest_path_to_self_is_empty() {
        let g = setup_graph();
        let path = g.shortest_path("a", "a").unwrap();
        assert_eq!(path.hops, 0);
        assert_eq!(path.nodes, vec!["a".to_string()]);
    }

    #[test]
    fn test_dijkstra_finds_cheapest_path() {
        let mut g = FleetGraph::new();
        g.add_node("a", "A", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        g.add_node("b", "B", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        g.add_node("c", "C", NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
        g.add_edge("a", "b", 5.0, "depends_on").unwrap();
        g.add_edge("b", "c", 1.0, "depends_on").unwrap();
        g.add_edge("a", "c", 10.0, "depends_on").unwrap();
        let dist = g.dijkstra("a");
        assert!((dist["c"].0 - 6.0).abs() < 1e-9);
        assert_eq!(
            dist["c"].1,
            vec!["a".to_string(), "b".to_string(), "c".to_string()]
        );
    }

    #[test]
    fn test_stats() {
        let g = setup_graph();
        let stats = g.stats();
        assert_eq!(stats.nodes, 4);
        assert_eq!(stats.edges, 4);
        assert_eq!(stats.components, 1);
        assert_eq!(stats.largest_component, 4);
        assert_eq!(stats.max_degree, 3);
        assert!((stats.avg_degree - 2.0).abs() < 1e-9);
    }

    #[test]
    fn test_default_graph_is_empty() {
        let g = FleetGraph::default();
        assert_eq!(g.stats().nodes, 0);
        assert_eq!(g.stats().edges, 0);
        assert!(g.pagerank(5, 0.85).unwrap().is_empty());
    }

    #[test]
    fn test_nodes_by_type() {
        let g = setup_graph();
        let agents = g.nodes_by_type(&NodeType::Agent);
        assert_eq!(agents.len(), 2);
        let rooms = g.nodes_by_type(&NodeType::Room);
        assert_eq!(rooms.len(), 1);
    }

    #[test]
    fn test_subgraph_drops_edges_leaving_the_set() {
        let g = setup_graph();
        let ids = HashSet::from(["a".to_string(), "b".to_string()]);
        let sub = g.subgraph(&ids);
        assert_eq!(sub.stats().edges, 1);
    }
}
