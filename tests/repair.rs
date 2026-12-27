use plato_fleet_graph::*;
use std::collections::HashMap;

fn graph(n: usize, edges: &[(usize, usize)]) -> FleetGraph {
    let mut g = FleetGraph::new();
    for i in 0..n {
        let id = i.to_string();
        g.add_node(&id, &id, NodeType::Agent, 1.0, HashMap::new())
            .unwrap();
    }
    for &(a, b) in edges {
        g.add_edge(&a.to_string(), &b.to_string(), 1.0, "x")
            .unwrap();
    }
    g
}

/// Slow and plain: list every simple path, keep the shortest ones.
fn all_paths(n: usize, edges: &[(usize, usize)], s: usize, t: usize) -> Vec<Vec<usize>> {
    let mut found: Vec<Vec<usize>> = Vec::new();
    let mut stack = vec![vec![s]];
    while let Some(p) = stack.pop() {
        let last = p[p.len() - 1];
        if last == t {
            found.push(p);
            continue;
        }
        for v in 0..n {
            if edges.contains(&(last, v)) && !p.contains(&v) {
                let mut q = p.clone();
                q.push(v);
                stack.push(q);
            }
        }
    }
    let best = found.iter().map(Vec::len).min().unwrap_or(0);
    found.retain(|p| p.len() == best);
    found
}

#[test]
fn centrality_matches_counting_every_path() {
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for _ in 0..200 {
        let n = 3 + (next() % 4) as usize;
        let mut edges = Vec::new();
        for a in 0..n {
            for b in 0..n {
                if a != b && next() % 100 < 35 {
                    edges.push((a, b));
                }
            }
        }
        let g = graph(n, &edges);
        for v in 0..n {
            let mut between = 0.0;
            let (mut reached, mut total) = (0.0, 0.0);
            for s in 0..n {
                for t in (0..n).filter(|&t| t != s) {
                    let paths = all_paths(n, &edges, s, t);
                    if paths.is_empty() {
                        continue;
                    }
                    if s == v {
                        reached += 1.0;
                        total += (paths[0].len() - 1) as f64;
                    }
                    if s != v && t != v {
                        let through = paths.iter().filter(|p| p.contains(&v)).count();
                        between += through as f64 / paths.len() as f64;
                    }
                }
            }
            let c = g.centrality(&v.to_string()).unwrap();
            let want_close = if total > 0.0 {
                reached / total * reached / (n - 1) as f64
            } else {
                0.0
            };
            let want_between = between / ((n - 1) * (n - 2)) as f64;
            assert!((c.betweenness - want_between).abs() < 1e-9, "{edges:?} {v}");
            assert!((c.closeness - want_close).abs() < 1e-9, "{edges:?} {v}");
        }
    }
}

#[test]
fn bad_input_is_refused() {
    let mut g = graph(2, &[]);
    assert!(g.add_edge("0", "zz", 1.0, "x").is_err());
    assert!(g.add_edge("0", "1", -1.0, "x").is_err());
    assert!(g.add_edge("0", "1", f64::NAN, "x").is_err());
    assert!(g.pagerank(usize::MAX, 0.85).is_err());
    assert!(g.pagerank(5, 1.5).is_err());
    assert!(g.shortest_path("zz", "zz").is_none());
    assert!(g.dijkstra("zz").is_empty());
    assert!(g.centrality("zz").is_none());
}
