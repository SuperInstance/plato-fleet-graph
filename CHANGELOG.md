# Changelog

## 0.2.0 (Rust crate)

- Betweenness was a reachability formula (it could be negative) and closeness counted the node itself. Both are now the standard measures; `Centrality::pagerank` is filled in.
- PageRank no longer drops nodes without incoming edges.
- `add_node`, `add_edge` and `pagerank` return errors for unknown nodes, unusable weights and unusable parameters. `centrality` returns `None` for an unknown node.
- Unknown nodes have no paths.
- The description no longer claims community detection.
