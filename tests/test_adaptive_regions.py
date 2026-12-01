import json

import numpy as np
import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.study_graphs import load_study_graph, make_query_splits
from cmnav.methods.adaptive_regions import failure_guided_split, selection_score


def test_certified_identity_contraction_keeps_directed_action_semantics(tmp_path):
    path = tmp_path / "graph.json"
    path.write_text(json.dumps({"nodes": [{"id": index} for index in range(4)],
        "identity_certificates": [{}], "edges": [
            {"kind": "actual_action", "from": 0, "to": 1, "cost": 1},
            {"kind": "identity", "from": 1, "to": 2, "cost": 0},
            {"kind": "identity", "from": 2, "to": 1, "cost": 0},
            {"kind": "actual_action", "from": 2, "to": 3, "cost": 1}]}))
    graph, conversion = load_study_graph(path, "test")
    assert graph.n_states == 3
    assert graph.edges == ((0, 1), (1, 2))
    assert conversion["raw_to_state"] == [0, 1, 1, 2]


def test_query_splits_are_disjoint_and_exclude_previous_tasks():
    graph = BenchmarkGraph(20, tuple((index, index + 1) for index in range(19)), "chain")
    splits, distances = make_query_splits(graph, seed=8, counts={"train": 12, "dev": 12, "test": 12}, excluded=[(0, 19)])
    pairs = [tuple(pair) for group in splits.values() for pair in group]
    assert len(set(pairs)) == 36
    assert (0, 19) not in pairs
    assert all(distances[source, target] > 0 for source, target in pairs)


def test_failure_guided_split_covers_connected_regions_without_test_input():
    graph = BenchmarkGraph(12, tuple((index, index + 1) for index in range(11)), "chain")
    class Model:
        Q = torch.eye(12)
        V = torch.zeros((12, 11))
        edges = graph.edges
    partition, evidence = failure_guided_split(graph, {"regions": [list(range(12))]}, [Model()],
        [{"success": False, "nodes": [4, 5, 6, 5]}], minimum_size=3)
    assert sorted(node for region in partition["regions"] for node in region) == list(range(12))
    assert all(region == list(range(min(region), max(region) + 1)) for region in partition["regions"])
    assert evidence["uses_development_or_test_paths"] is False


def test_selection_does_not_reward_extra_capacity_without_success_gain():
    records = [{"success": True}, {"success": False}]
    small = selection_score(records, parameters=100, baseline_parameters=100, portals=0, states=20, penalty=.01)
    large = selection_score(records, parameters=200, baseline_parameters=100, portals=10, states=20, penalty=.01)
    assert small["score"] > large["score"]
