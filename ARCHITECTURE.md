# Architecture: plato-fleet-graph

## Language Choice: Rust

### Why Rust

Graph algorithms are computationally intensive. Fleet topology analysis with
10K nodes and 50K edges means O(V*E) operations per analysis pass.

### Why not NetworkX

NetworkX is excellent for research. But every node is a Python dict with
hash table overhead. For fleet-scale topology (10K+ agents), memory can matter.

### Why not Neo4j

Neo4j adds: network latency (~5ms/query), query parsing (Cypher), connection
pooling, and schema management. Worth it for persistent, multi-tenant graph DB.
Our use case: transient fleet analysis — build graph, analyze, discard.

### Architecture

```
FleetGraph {
    nodes: HashMap<String, Node>
    adjacency: HashMap<String, Vec<Edge>>     // outgoing
    reverse_adj: HashMap<String, Vec<Edge>>   // incoming
}

Algorithms:
    BFS → shortest_path (unweighted)
    Dijkstra → weighted distances from one source
    BFS → connected components
    Power iteration → PageRank
    Brandes → betweenness; BFS → closeness
```
