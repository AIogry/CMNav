"""Validated frozen graph/replay/cohort inputs for regional CML comparisons."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from cmnav.data.graph_benchmarks import BenchmarkGraph, build_benchmark
from cmnav.data.graph_queries import stratified_queries
from cmnav.data.graph_walks import balanced_edge_walks
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.runtime.artifacts import sha256_file


def _frozen(spec, key, hashes):
    path = Path(spec[key]).resolve()
    digest = sha256_file(path)
    if digest != spec[key + "_sha256"]:
        raise ValueError(f"Frozen {key} fingerprint differs from the protocol")
    hashes[str(path)] = digest
    return json.loads(path.read_text())


def graph_and_tasks(spec, protocol, index, hashes):
    if spec["family"] == "frozen_observed":
        data = _frozen(spec, "graph_path", hashes)
        if data.get("kind") != "oracle_observed_graph":
            raise ValueError("Expected an explicitly observed oracle-state graph")
        graph = BenchmarkGraph(len(data["positions"]), tuple(map(tuple, data["edges"])),
            "mp3d_observed", {"scene_id": spec["scene_id"],
            "positions_for_audit_only": [[p[0], p[2]] for p in data["positions"]],
            "source_graph_sha256": spec["graph_path_sha256"],
            "information": "frozen_observed_directed_edges;no_reverse_edges_inferred;no_visual_execution"})
        cohort = _frozen(spec, "tasks_path", hashes)
        tasks = [tuple(pair) for pair in cohort["historical"] + cohort["new_stratified"]]
        selection = {"source": str(Path(spec["tasks_path"]).resolve()),
                     "source_sha256": spec["tasks_path_sha256"],
                     "historical": len(cohort["historical"]),
                     "previously_explored_stratified": len(cohort["new_stratified"]),
                     "scope": "reused_development_queries_on_one_known_scene"}
    else:
        graph = build_benchmark(spec)
        tasks = selection = None
    distances = shortest_step_distances(graph)
    if tasks is None:
        tasks, selection = stratified_queries(distances, protocol["query_bins"],
            protocol["queries_per_bin"], protocol["task_seed"] + index)
        if graph.family == "parallel_routes" and (0, 2) not in tasks:
            tasks = [(0, 2), *tasks]
            selection["additional_predeclared_counterexample"] = [0, 2]
    if len(set(tasks)) != len(tasks) or not tasks:
        raise ValueError("Task cohort must be nonempty and contain unique endpoint pairs")
    for start, goal in tasks:
        if not 0 <= start < graph.n_states or not 0 <= goal < graph.n_states or start == goal or distances[start, goal] < 1:
            raise ValueError("Task cohort contains invalid or unreachable endpoints")
    return graph, distances, tasks, selection


def training_replay(spec, protocol, graph, seed, hashes):
    if spec["family"] == "frozen_observed":
        walks = _frozen(spec, "walks_path", hashes)
        if walks.get("source", {}).get("graph_sha256") != spec["graph_path_sha256"]:
            raise ValueError("Frozen replay belongs to a different graph")
    else:
        walks = balanced_edge_walks(graph.n_states, graph.edges,
            visits_per_edge=protocol["visits_per_edge"], seed=seed)
    counts = Counter()
    for row in walks["trajectories"]:
        previous = None
        for source, action, target in row["transitions"]:
            if not 0 <= action < len(graph.edges) or graph.edges[action] != (source, target):
                raise ValueError("Replay transition differs from the observed graph")
            if previous is not None and previous != source:
                raise ValueError("Replay contains an invented reset link")
            previous = target
            counts[action] += 1
    if counts != Counter({a: protocol["visits_per_edge"] for a in range(len(graph.edges))}):
        raise ValueError("Replay does not match the declared edge visit quota")
    return walks
