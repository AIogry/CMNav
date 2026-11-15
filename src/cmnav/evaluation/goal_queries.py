"""Exhaustive finite-graph audits; distance labels never enter goal queries."""
from __future__ import annotations

from collections import Counter, deque
from time import perf_counter
from typing import Any

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.planning.goal_queries import rollout_goal_query


def shortest_step_distances(graph: BenchmarkGraph) -> np.ndarray:
    """Independent unweighted BFS reference, with -1 for unreachable pairs."""
    distances = np.full((graph.n_states, graph.n_states), -1, dtype=np.int64)
    outgoing = graph.outgoing()
    for start in range(graph.n_states):
        distances[start, start] = 0
        queue = deque([start])
        while queue:
            source = queue.popleft()
            for action in outgoing[source]:
                target = graph.edges[action][1]
                if distances[start, target] < 0:
                    distances[start, target] = distances[start, source] + 1
                    queue.append(target)
    return distances


def evaluate_goal_queries(graph: BenchmarkGraph, q: np.ndarray, w: np.ndarray, *,
                          reference: str, distances: np.ndarray | None = None,
                          max_steps: int | None = None,
                          tasks: list[tuple[int, int]] | None = None,
                          oracle_guard: bool = False) -> dict[str, Any]:
    distances = shortest_step_distances(graph) if distances is None else distances
    if distances.shape != (graph.n_states, graph.n_states):
        raise ValueError("Reference distances do not cover the graph")
    records, lengths, stretch = [], [], []
    status_counts: Counter[str] = Counter()
    query_count = 0
    started = perf_counter()
    pairs = ([(int(s), int(g)) for s, g in zip(*np.where(distances > 0))] if tasks is None else tasks)
    if len(set(pairs)) != len(pairs):
        raise ValueError("Task pairs must be unique")
    for start, goal in pairs:
        if not 0 <= start < graph.n_states or not 0 <= goal < graph.n_states or distances[start, goal] <= 0:
            raise ValueError("Tasks must be distinct reachable graph endpoints")
        result = rollout_goal_query(graph, q, w, start, goal, reference=reference, max_steps=max_steps,
                                    oracle_goal_distances=distances[:, goal] if oracle_guard else None)
        # Audit independently before counting a success, including the final edge.
        node = start
        for action in result["actions"]:
            if graph.edges[action][0] != node:
                raise AssertionError("Planner returned a discontinuous executable route")
            node = graph.edges[action][1]
        if result["success"] != (node == goal):
            raise AssertionError("Planner arrival declaration disagrees with graph execution")
        result["shortest_steps"] = int(distances[start, goal])
        result["path_stretch"] = result["steps"] / result["shortest_steps"] if result["success"] else None
        records.append(result)
        status_counts[result["status"]] += 1
        query_count += result["score_queries"]
        if result["success"]:
            lengths.append(result["steps"])
            stretch.append(result["path_stretch"])
    return {"summary": {"reachable_nonidentity_pairs": len(records), "successes": len(lengths),
                        "success_rate": len(lengths) / len(records) if records else None,
                        "excluded_unreachable_pairs": int((distances < 0).sum()),
                        "excluded_identity_pairs": graph.n_states, "status_counts": dict(status_counts),
                        "mean_success_steps": float(np.mean(lengths)) if lengths else None,
                        "mean_success_stretch": float(np.mean(stretch)) if stretch else None,
                        "max_success_stretch": max(stretch) if stretch else None,
                        "score_queries": query_count, "evaluation_seconds": perf_counter() - started,
                        "pair_selection": "all_reachable_distinct_pairs" if tasks is None else "provided_reachable_subset",
                        "distance_labels_used_by_planner": oracle_guard}, "tasks": records}
