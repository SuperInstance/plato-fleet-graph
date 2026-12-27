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

## Installation

```toml
[dependencies]
plato-fleet-graph = "0.2"
```

## Example

See [`examples/basic.rs`](examples/basic.rs) for the smallest working use:

```sh
cargo run --example basic
```

## Limitations

This is a 0.x research-grade crate: the API may change between minor versions, and it has not been independently audited. Where results are numerical, they are computed in floating point with tolerances, so validate against your own references before relying on them in production.

## Links

- API docs: https://docs.rs/plato-fleet-graph
- crates.io: https://crates.io/crates/plato-fleet-graph
- Sibling crate: [plato-midi-bridge](https://crates.io/crates/plato-midi-bridge)
- Sibling crate: [plato-timing](https://crates.io/crates/plato-timing)
- Sibling crate: [plato-runtime-kernel](https://crates.io/crates/plato-runtime-kernel)
- Sibling crate: [plato-tile-room-bridge](https://crates.io/crates/plato-tile-room-bridge)

## License

MIT
