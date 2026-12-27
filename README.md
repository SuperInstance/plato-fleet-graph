# plato-fleet-graph

A fleet dependency graph, in two packages that share a name.

## Install

```sh
cargo add plato-fleet-graph   # the Rust crate
pip install plato-fleet-graph # the Python package
```

The Rust crate is an in-memory directed graph: fewest-hop and lightest paths, weakly connected components, centrality (degree, betweenness, closeness) and PageRank. It has no community detection and no impact analysis. Impact analysis is in the Python package.

```rust
use plato_fleet_graph::{FleetGraph, GraphError, NodeType};

fn main() -> Result<(), GraphError> {
    let mut g = FleetGraph::new();
    for id in ["a", "b", "c"] {
        g.add_node(id, id, NodeType::Agent, 1.0, Default::default())?;
    }
    g.add_edge("a", "b", 1.0, "depends_on")?;
    g.add_edge("b", "c", 1.0, "depends_on")?;
    assert_eq!(g.shortest_path("a", "c").map(|p| p.hops), Some(2));
    assert_eq!(g.centrality("b").map(|c| c.betweenness), Some(0.5));
    Ok(())
}
```

## Version history

See [CHANGELOG.md](CHANGELOG.md). Current release: see crates.io.

## License

MIT
