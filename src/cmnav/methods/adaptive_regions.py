"""Connected split proposals using training failures and learned transitions."""
from __future__ import annotations

import heapq

import numpy as np


def failure_guided_split(graph, partition, models, task_records, *, minimum_size=4):
    regions = partition["regions"]
    difficulty = np.zeros(graph.n_states, dtype=float)
    for row in task_records:
        if not row["success"]:
            for node in row["nodes"][-8:]:
                difficulty[node] += 1.
    eligible = [index for index, nodes in enumerate(regions) if len(nodes) >= 2 * minimum_size]
    if not eligible:
        return None, {"reason": "no_region_large_enough"}
    region_id = max(eligible, key=lambda index: (float(difficulty[regions[index]].sum()), len(regions[index]), -index))
    nodes = sorted(regions[region_id])
    model = models[region_id]
    if model is None:
        return None, {"reason": "region_has_no_transitions", "region": region_id}
    encoding = model.Q.detach().cpu().numpy().astype(np.float64)
    forward = model.V.detach().cpu().numpy().astype(np.float64)
    local_edges = model.edges
    lengths = np.asarray([np.linalg.norm(encoding[:, target] - encoding[:, source]) for source, target in local_edges])
    residuals = np.asarray([np.linalg.norm(encoding[:, target] - encoding[:, source] - forward[:, action])
                            for action, (source, target) in enumerate(local_edges)])
    lengths /= max(float(np.median(lengths)), 1e-8)
    residuals /= max(float(np.median(residuals)), 1e-8)
    adjacency = {node: {} for node in nodes}
    for action, (source, target) in enumerate(local_edges):
        first, second = nodes[source], nodes[target]
        cost = float(1. + min(lengths[action], 10.) + min(residuals[action], 10.))
        adjacency[first][second] = min(cost, adjacency[first].get(second, float("inf")))
        adjacency[second][first] = adjacency[first][second]

    def distances_from(start):
        distances, queue = {start: 0.}, [(0., start)]
        while queue:
            distance, node = heapq.heappop(queue)
            if distance != distances[node]:
                continue
            for neighbor, cost in adjacency[node].items():
                candidate = distance + cost
                if candidate < distances.get(neighbor, float("inf")):
                    distances[neighbor] = candidate
                    heapq.heappush(queue, (candidate, neighbor))
        return distances

    anchor = max(nodes, key=lambda node: (difficulty[node], -node))
    distances = distances_from(anchor)
    if len(distances) != len(nodes):
        return None, {"reason": "region_not_weakly_connected", "region": region_id}
    farthest = max(nodes, key=lambda node: (distances[node], -node))
    seed_options = [(anchor, farthest)]
    far_distances = distances_from(farthest)
    seed_options.append((farthest, max(nodes, key=lambda node: (far_distances[node], -node))))
    for first, second in seed_options:
        assignment, queue = {}, [(0., 0, first), (0., 1, second)]
        heapq.heapify(queue)
        while queue:
            distance, label, node = heapq.heappop(queue)
            if node in assignment:
                continue
            assignment[node] = label
            for neighbor, cost in adjacency[node].items():
                if neighbor not in assignment:
                    heapq.heappush(queue, (distance + cost, label, neighbor))
        children = [sorted(node for node in nodes if assignment[node] == label) for label in (0, 1)]
        if min(map(len, children)) >= minimum_size:
            updated = [list(region) for index, region in enumerate(regions) if index != region_id] + children
            updated.sort(key=min)
            return {"schema": "cmnav.graph_partition.v1", "method": "failure_prediction_connected_split",
                    "regions": updated, "information": "training_query_failure_locations_and_learned_Q_V_on_observed_adjacency"}, {
                        "region": region_id, "parent_nodes": nodes, "children": children,
                        "seeds": [first, second], "training_failures": sum(not row["success"] for row in task_records),
                        "region_difficulty": float(difficulty[nodes].sum()),
                        "normalized_prediction_residual_mean": float(residuals.mean()),
                        "uses_development_or_test_paths": False}
    return None, {"reason": "unbalanced_candidate", "region": region_id}


def selection_score(records, *, parameters, baseline_parameters, portals, states, penalty):
    if not records:
        raise ValueError("Selection needs development query results")
    success = sum(row["success"] for row in records) / len(records)
    capacity_cost = penalty * max(0., parameters / baseline_parameters - 1.)
    interface_cost = penalty * portals / states
    return {"score": success - capacity_cost - interface_cost, "success_rate": success,
            "capacity_penalty": capacity_cost, "interface_penalty": interface_cost}
