"""Frozen graph inputs and disjoint queries for privileged planning studies."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.runtime.artifacts import sha256_file


def load_study_graph(path, scene_id):
    path = Path(path).resolve()
    payload = json.loads(path.read_text())
    metadata = {"scene_id": scene_id, "source_path": str(path),
                "source_sha256": sha256_file(path), "protocol": "privileged_observed_graph_learning"}
    if payload.get("kind") == "oracle_observed_graph":
        graph = BenchmarkGraph(len(payload["positions"]), tuple(map(tuple, payload["edges"])),
                               "mp3d_position_graph", metadata)
        return graph, {"raw_to_state": list(range(graph.n_states)), "raw_nodes": graph.n_states,
                       "identity_edges_contracted": 0, "edge_cost_unit": "observed_position_transition"}
    if not {"nodes", "edges", "identity_certificates"}.issubset(payload):
        raise ValueError("Unknown research graph schema")
    node_count = len(payload["nodes"])
    if [row["id"] for row in payload["nodes"]] != list(range(node_count)):
        raise ValueError("Raw observation IDs must be consecutive")
    parent = list(range(node_count))

    def representative(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    identities = []
    for edge in payload["edges"]:
        if edge["kind"] == "actual_action":
            if edge["cost"] != 1:
                raise ValueError("Actual actions must have unit cost")
        else:
            if edge["cost"] != 0:
                raise ValueError("Certified identity connections must have zero cost")
            identities.append(edge)
            first, second = representative(edge["from"]), representative(edge["to"])
            parent[max(first, second)] = min(first, second)
    representatives = sorted({representative(node) for node in range(node_count)})
    indices = {node: index for index, node in enumerate(representatives)}
    mapping = [indices[representative(node)] for node in range(node_count)]
    transitions = [(mapping[edge["from"]], mapping[edge["to"]])
                   for edge in payload["edges"] if edge["kind"] == "actual_action"]
    edges = tuple(sorted({pair for pair in transitions if pair[0] != pair[1]}))
    conversion = {"raw_nodes": node_count, "states_after_certified_identity_contraction": len(indices),
                  "raw_to_state": mapping, "identity_edges_contracted": len(identities),
                  "actual_action_occurrences": len(transitions),
                  "positive_cost_self_actions_omitted": sum(source == target for source, target in transitions),
                  "edge_cost_unit": "one_recorded_primitive_action",
                  "semantics": "Only certified exact identities contracted; no proximity or reverse edges added"}
    metadata["representation"] = conversion["semantics"]
    return BenchmarkGraph(len(indices), edges, "mp3d_raw_observation_graph", metadata), conversion


def make_query_splits(graph, *, seed, counts, excluded=()):
    distances = shortest_step_distances(graph)
    excluded = {tuple(pair) for pair in excluded}
    bins = [(1, 5), (6, 20), (21, 80), (81, 200), (201, graph.n_states)]
    generator = np.random.default_rng(seed)
    buckets = []
    for lower, upper in bins:
        pairs = [tuple(map(int, pair)) for pair in np.argwhere((distances >= lower) & (distances <= upper))
                 if tuple(map(int, pair)) not in excluded]
        generator.shuffle(pairs)
        buckets.append(pairs)
    result, used = {}, set()
    for name, count in counts.items():
        selected = []
        while len(selected) < count:
            progressed = False
            for bucket in buckets:
                while bucket and bucket[-1] in used:
                    bucket.pop()
                if bucket and len(selected) < count:
                    pair = bucket.pop()
                    selected.append(list(pair))
                    used.add(pair)
                    progressed = True
            if not progressed:
                raise ValueError("Not enough distinct reachable queries for declared splits")
        result[name] = selected
    return result, distances
