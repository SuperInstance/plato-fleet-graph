"""Tests for the public API of :mod:`plato_fleet_graph`.

The suite covers the dependency-graph behaviour of
``plato_fleet_graph.graph.FleetGraph``: crate registration, dependency
edges, impact (reverse transitive closure) analysis, layer classification and
the aggregate statistics.

Every test is deterministic: the graph is built in-memory, no I/O, no clock
and no randomness are involved. Where the ordering of the returned
collections is an implementation detail, the assertions compare sorted copies
instead of relying on the exact sequence.
"""

import plato_fleet_graph
from plato_fleet_graph import FleetGraph


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def linear_graph():
    """core <- app <- ui, plus a second dependent of app.

    Layers are: core = foundation, app = core, ui = midlayer.
    """
    g = FleetGraph()
    g.add_crate("core")
    g.add_dependency("app", "core")
    g.add_dependency("ui", "app")
    g.add_dependency("cli", "app")
    return g


def chain_graph(length):
    """A chain of `length` crates, each depending on the next one."""
    g = FleetGraph()
    for i in range(length):
        g.add_crate(f"c{i}")
    for i in range(length - 1):
        g.add_dependency(f"c{i}", f"c{i + 1}")
    return g


# --------------------------------------------------------------------------
# construction and crate registration
# --------------------------------------------------------------------------

def test_new_graph_has_no_nodes():
    assert FleetGraph().nodes == []


def test_new_graph_has_no_edges():
    assert FleetGraph().edges == []


def test_new_graph_stats_are_all_zero():
    assert FleetGraph().stats == {"crates": 0, "edges": 0, "layers": {}}


def test_add_crate_is_idempotent():
    g = FleetGraph()
    g.add_crate("alpha")
    g.add_crate("alpha")
    assert g.nodes == ["alpha"]
    assert g.edges == []


def test_add_crate_stores_metadata_on_first_registration():
    g = FleetGraph()
    g.add_crate("alpha", {"team": "core"})
    assert g._meta["alpha"] == {"team": "core"}


def test_add_crate_metadata_is_not_overwritten():
    g = FleetGraph()
    g.add_crate("alpha", {"team": "core"})
    g.add_crate("alpha", {"team": "platform"})
    assert g._meta["alpha"] == {"team": "core"}


def test_add_crate_without_metadata_defaults_to_empty_mapping():
    g = FleetGraph()
    g.add_crate("alpha")
    assert g._meta["alpha"] == {}


# --------------------------------------------------------------------------
# dependency edges
# --------------------------------------------------------------------------

def test_add_dependency_registers_both_endpoints():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert sorted(g.nodes) == ["app", "core"]


def test_add_dependency_records_the_forward_edge():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert g.dependencies("app") == ["core"]


def test_add_dependency_records_the_reverse_edge():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert g.dependents("core") == ["app"]


def test_add_dependency_ignores_duplicates():
    g = FleetGraph()
    g.add_dependency("app", "core")
    g.add_dependency("app", "core")
    assert g.dependencies("app") == ["core"]
    assert g.dependents("core") == ["app"]
    assert g.edges == [("app", "core")]


def test_add_dependency_keeps_multiple_distinct_dependencies():
    g = FleetGraph()
    g.add_dependency("app", "core")
    g.add_dependency("app", "http")
    assert g.dependencies("app") == ["core", "http"]


def test_add_dependency_can_reference_an_existing_crate():
    g = FleetGraph()
    g.add_crate("core")
    g.add_dependency("app", "core")
    assert g.nodes == ["core", "app"]
    assert g.edges == [("app", "core")]


def test_self_dependency_is_recorded():
    g = FleetGraph()
    g.add_dependency("a", "a")
    assert g.dependencies("a") == ["a"]
    assert g.dependents("a") == ["a"]


# --------------------------------------------------------------------------
# lookup behaviour and error paths
# --------------------------------------------------------------------------

def test_dependencies_of_unknown_crate_is_empty():
    assert FleetGraph().dependencies("missing") == []


def test_dependents_of_unknown_crate_is_empty():
    assert FleetGraph().dependents("missing") == []


def test_dependencies_returns_a_copy():
    g = FleetGraph()
    g.add_dependency("app", "core")
    deps = g.dependencies("app")
    deps.append("injected")
    assert g.dependencies("app") == ["core"]


def test_dependents_returns_a_copy():
    g = FleetGraph()
    g.add_dependency("app", "core")
    dependents = g.dependents("core")
    dependents.append("injected")
    assert g.dependents("core") == ["app"]


# --------------------------------------------------------------------------
# nodes and edges views
# --------------------------------------------------------------------------

def test_nodes_preserve_registration_order():
    g = FleetGraph()
    g.add_crate("zulu")
    g.add_crate("alpha")
    g.add_crate("mike")
    assert g.nodes == ["zulu", "alpha", "mike"]


def test_edges_list_source_target_pairs():
    g = FleetGraph()
    g.add_dependency("app", "core")
    g.add_dependency("ui", "app")
    assert g.edges == [("app", "core"), ("ui", "app")]


# --------------------------------------------------------------------------
# impact analysis
# --------------------------------------------------------------------------

def test_impact_of_unknown_crate_is_empty():
    g = FleetGraph()
    assert g.impact("missing") == {
        "crate": "missing",
        "direct_dependents": 0,
        "total_impact": 0,
        "affected": [],
    }


def test_impact_result_has_the_expected_keys():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert set(g.impact("core")) == {
        "crate",
        "direct_dependents",
        "total_impact",
        "affected",
    }


def test_impact_reports_direct_dependents():
    g = linear_graph()
    assert g.impact("app")["direct_dependents"] == 2


def test_impact_is_transitive():
    g = linear_graph()
    impact = g.impact("core")
    assert impact["total_impact"] == 3
    assert impact["affected"] == ["app", "cli", "ui"]


def test_impact_of_leaf_crate_is_empty():
    g = linear_graph()
    assert g.impact("ui") == {
        "crate": "ui",
        "direct_dependents": 0,
        "total_impact": 0,
        "affected": [],
    }


def test_impact_ignores_outgoing_edges():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert g.impact("app")["total_impact"] == 0


def test_impact_counts_each_dependent_once_in_a_diamond():
    g = FleetGraph()
    g.add_dependency("left", "base")
    g.add_dependency("right", "base")
    g.add_dependency("top", "left")
    g.add_dependency("top", "right")
    impact = g.impact("base")
    assert impact["total_impact"] == 3
    assert impact["affected"] == ["left", "right", "top"]


def test_impact_affected_list_is_sorted():
    g = FleetGraph()
    g.add_dependency("zebra", "base")
    g.add_dependency("apple", "base")
    g.add_dependency("mango", "base")
    assert g.impact("base")["affected"] == ["apple", "mango", "zebra"]


def test_impact_on_a_cycle_includes_the_crate_itself():
    g = FleetGraph()
    g.add_dependency("a", "b")
    g.add_dependency("b", "a")
    impact = g.impact("a")
    assert impact["total_impact"] == 2
    assert impact["affected"] == ["a", "b"]


def test_impact_does_not_loop_forever_on_a_longer_cycle():
    g = FleetGraph()
    g.add_dependency("a", "b")
    g.add_dependency("b", "c")
    g.add_dependency("c", "a")
    impact = g.impact("a")
    assert impact["total_impact"] == 3
    assert impact["affected"] == ["a", "b", "c"]


# --------------------------------------------------------------------------
# layer classification
# --------------------------------------------------------------------------

def test_layer_of_unknown_crate_is_foundation():
    assert FleetGraph().layer("missing") == "foundation"


def test_layer_of_crate_without_dependencies_is_foundation():
    g = FleetGraph()
    g.add_crate("lonely")
    assert g.layer("lonely") == "foundation"


def test_layer_of_crate_with_only_leaf_dependencies_is_core():
    g = FleetGraph()
    g.add_dependency("app", "core")
    assert g.layer("app") == "core"


def test_layer_at_depth_two_is_midlayer():
    g = chain_graph(3)
    assert g.layer("c0") == "midlayer"


def test_layer_at_depth_three_is_midlayer():
    g = chain_graph(4)
    assert g.layer("c0") == "midlayer"


def test_layer_at_depth_four_is_facade():
    g = chain_graph(5)
    assert g.layer("c0") == "facade"


def test_layer_of_cyclic_crate_terminates():
    g = FleetGraph()
    g.add_dependency("x", "y")
    g.add_dependency("y", "x")
    assert g.layer("x") == "midlayer"
    assert g.layer("y") == "midlayer"


def test_layer_of_self_dependent_crate_is_core():
    g = FleetGraph()
    g.add_dependency("a", "a")
    assert g.layer("a") == "core"


# --------------------------------------------------------------------------
# aggregate statistics
# --------------------------------------------------------------------------

def test_stats_count_crates_and_edges():
    g = linear_graph()
    stats = g.stats
    assert stats["crates"] == 4
    assert stats["edges"] == 3


def test_stats_count_layers():
    g = linear_graph()
    assert g.stats["layers"] == {"foundation": 1, "core": 1, "midlayer": 2}


def test_stats_include_isolated_crates_as_foundation():
    g = FleetGraph()
    g.add_crate("lonely")
    assert g.stats == {"crates": 1, "edges": 0, "layers": {"foundation": 1}}


def test_stats_reflect_added_dependencies():
    g = FleetGraph()
    g.add_crate("a")
    g.add_crate("b")
    assert g.stats["edges"] == 0
    g.add_dependency("a", "b")
    assert g.stats["edges"] == 1


# --------------------------------------------------------------------------
# package surface
# --------------------------------------------------------------------------

def test_package_exports_fleetgraph():
    assert plato_fleet_graph.FleetGraph is FleetGraph


def test_package_exposes_a_version():
    assert plato_fleet_graph.__version__ == "0.1.0"
