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
