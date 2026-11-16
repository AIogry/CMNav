"""Finite, fully observed graph problems for mechanism diagnostics.

Graphs here are controlled inputs, not graphs recovered from visual observations.
Directed edges have separate action IDs; adding a reverse edge is always explicit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from numbers import Integral
from typing import Any, Sequence

import numpy as np


@dataclass(frozen=True)
class BenchmarkGraph:
    n_states: int
    edges: tuple[tuple[int, int], ...]
    family: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.n_states, bool) or not isinstance(self.n_states, Integral) or self.n_states < 2:
            raise ValueError("A benchmark graph needs at least two states")
        if not self.edges or len(set(self.edges)) != len(self.edges):
            raise ValueError("Benchmark edges must be nonempty and unique")
        for source, target in self.edges:
            if any(isinstance(node, bool) or not isinstance(node, Integral)
                   or not 0 <= node < self.n_states for node in (source, target)) or source == target:
                raise ValueError("Benchmark edges require distinct valid integer endpoints")

    def outgoing(self) -> tuple[tuple[int, ...], ...]:
        rows: list[list[int]] = [[] for _ in range(self.n_states)]
        for action, (source, _) in enumerate(self.edges):
            rows[source].append(action)
        return tuple(tuple(row) for row in rows)

    def incidence(self) -> np.ndarray:
        result = np.zeros((self.n_states, len(self.edges)), dtype=np.float64)
        for action, (source, target) in enumerate(self.edges):
            result[source, action] = -1.
            result[target, action] = 1.
        return result

    @property
    def bidirected(self) -> bool:
        pairs = set(self.edges)
        return all((target, source) in pairs for source, target in pairs)

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "cmnav.benchmark_graph.v1", "n_states": self.n_states,
                "edges": [list(edge) for edge in self.edges], "family": self.family,
                "edge_cost_unit": "one_observed_directed_transition", "metadata": self.metadata}


def bidirected_graph(n_states: int, edges: Sequence[tuple[int, int]], *,
                     family: str, metadata: dict[str, Any] | None = None) -> BenchmarkGraph:
    pairs = set(edges)
    pairs.update((target, source) for source, target in edges)
    return BenchmarkGraph(n_states, tuple(sorted(pairs)), family, metadata or {})


def parallel_routes(branches: int, length: int) -> BenchmarkGraph:
    """Two adjacent hubs, each with k disjoint length-L paths to a shared goal.

    For the exact inverse, the hub-to-hub score beats every branch score iff
    k*L > k+L. This generates a strict, non-tie two-cycle under re-querying.
    """
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 2 for v in (branches, length)):
        raise ValueError("branches and length must be integers >= 2")
    edges = [(0, 1)]
    n_states = 3
    for hub in (0, 1):
        for _ in range(branches):
            previous = hub
            for _ in range(length - 1):
                edges.append((previous, n_states))
                previous = n_states
                n_states += 1
            edges.append((previous, 2))
    return bidirected_graph(n_states, edges, family="parallel_routes",
                            metadata={"branches": branches, "length": length,
                                      "hubs": [0, 1], "diagnostic_goal": 2})


def regional_shortcut_trap(branches: int = 3) -> BenchmarkGraph:
    """Regional path whose global fixed-reference scores use outside shortcuts.

    Region 0..4 is a simple path. Parallel length-two outside routes connect
    node 1 to goal 4 and start 0 to node 3. For branches>2 the restricted
    global inverse cycles at 1,2, whereas the regional inverse succeeds.
    """
    if isinstance(branches, bool) or not isinstance(branches, Integral) or branches < 1:
        raise ValueError("branches must be a positive integer")
    edges = [(0, 1), (1, 2), (2, 3), (3, 4)]
    for node in range(5, 5+branches):
        edges.extend([(1, node), (node, 4)])
    for node in range(5+branches, 5+2*branches):
        edges.extend([(0, node), (node, 3)])
    return bidirected_graph(5+2*branches, edges, family="regional_shortcut_trap",
        metadata={"region_nodes": list(range(5)), "branches": branches, "diagnostic_query": [0, 4]})


def random_connected(n_states: int, probability: float, seed: int) -> BenchmarkGraph:
    if n_states < 2 or not 0 <= probability <= 1:
        raise ValueError("Invalid random graph size or extra-edge probability")
    rng = np.random.default_rng(seed)
    edges = {(int(rng.integers(target)), target) for target in range(1, n_states)}
    edges.update((source, target) for source in range(n_states)
                 for target in range(source + 1, n_states) if rng.random() < probability)
    return bidirected_graph(n_states, sorted(edges), family="random_connected",
                            metadata={"probability": probability, "seed": seed})


def hanoi(disks: int) -> BenchmarkGraph:
    if isinstance(disks, bool) or not isinstance(disks, Integral) or not 1 <= disks <= 5:
        raise ValueError("Hanoi disks must be an integer between 1 and 5")
    edges = []
    for state in range(3 ** disks):
        pegs = [(state // 3 ** disk) % 3 for disk in range(disks)]
        top = [next((disk for disk in range(disks) if pegs[disk] == peg), disks) for peg in range(3)]
        for source_peg, disk in enumerate(top):
            if disk == disks:
                continue
            for target_peg in range(3):
                if target_peg != source_peg and disk < top[target_peg]:
                    edges.append((state, state + (target_peg - source_peg) * 3 ** disk))
    return BenchmarkGraph(3 ** disks, tuple(sorted(edges)), "hanoi", {"disks": disks})


def directed_connected(n_states: int, probability: float, seed: int) -> BenchmarkGraph:
    """A directed cycle guarantees reachability; extra arcs need not be reversible."""
    if n_states < 3 or not 0 <= probability <= 1:
        raise ValueError("Invalid directed graph size or extra-edge probability")
    rng = np.random.default_rng(seed)
    edges = {(node, (node + 1) % n_states) for node in range(n_states)}
    edges.update((source, target) for source in range(n_states) for target in range(n_states)
                 if source != target and rng.random() < probability)
    return BenchmarkGraph(n_states, tuple(sorted(edges)), "directed_connected",
                          {"probability": probability, "seed": seed})


def four_rooms(side: int, seed: int, *, directed_doors: bool = False) -> BenchmarkGraph:
    """Four square rooms with random doorway positions; all cells are states.

    Interiors are bidirected. Optional one-way doors form a directed cycle of
    rooms, preserving global reachability without inferring reverse actions.
    Room labels and coordinates are audit metadata, not planner inputs.
    """
    if isinstance(side, bool) or not isinstance(side, Integral) or side < 2:
        raise ValueError("Room side must be an integer >= 2")
    rng = np.random.default_rng(seed)
    width = 2 * side
    edges = set()
    regions, positions = [], []
    for y in range(width):
        for x in range(width):
            node = y * width + x
            regions.append((y // side) * 2 + x // side)
            positions.append([x, y])
            for dx, dy in ((1, 0), (0, 1)):
                nx, ny = x + dx, y + dy
                if nx < width and ny < width and nx // side == x // side and ny // side == y // side:
                    target = ny * width + nx
                    edges.update(((node, target), (target, node)))
    a, b, c, d = rng.integers(0, side, size=4).tolist()
    # Room order 0 -> 1 -> 3 -> 2 -> 0.
    doors = [(a * width + side - 1, a * width + side),
             ((side - 1) * width + side + b, side * width + side + b),
             ((side + c) * width + side, (side + c) * width + side - 1),
             (side * width + d, (side - 1) * width + d)]
    edges.update(doors)
    if not directed_doors:
        edges.update((t, s) for s, t in doors)
    return BenchmarkGraph(width * width, tuple(sorted(edges)), "four_rooms_directed" if directed_doors else "four_rooms",
                          {"room_side": side, "door_seed": seed, "door_edges": doors,
                           "directed_doors": directed_doors, "regions_for_audit_only": regions,
                           "positions_for_audit_only": positions})


def permute_graph(graph: BenchmarkGraph, seed: int) -> BenchmarkGraph:
    """Relabel nodes and actions without changing topology; preserve old-to-new map."""
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(graph.n_states).tolist()
    edges = [(permutation[s], permutation[t]) for s, t in graph.edges]
    rng.shuffle(edges)
    return BenchmarkGraph(graph.n_states, tuple(edges), graph.family,
                          {**graph.metadata, "permutation_seed": seed, "old_to_new": permutation})


def build_benchmark(spec: dict[str, Any]) -> BenchmarkGraph:
    family = spec["family"]
    if family == "parallel_routes":
        graph = parallel_routes(spec["branches"], spec["length"])
    elif family == "regional_shortcut_trap":
        graph = regional_shortcut_trap(spec.get("branches", 3))
    elif family == "random_connected":
        graph = random_connected(spec["n_states"], spec["probability"], spec["graph_seed"])
    elif family == "hanoi":
        graph = hanoi(spec["disks"])
    elif family == "directed_connected":
        graph = directed_connected(spec["n_states"], spec["probability"], spec["graph_seed"])
    elif family in {"four_rooms", "four_rooms_directed"}:
        graph = four_rooms(spec["room_side"], spec["graph_seed"], directed_doors=family.endswith("_directed"))
    elif family in {"path", "cycle", "directed_cycle"}:
        n = spec["n_states"]
        edges = [(i, i + 1) for i in range(n - 1)]
        if family != "path":
            edges.append((n - 1, 0))
        graph = (BenchmarkGraph(n, tuple(edges), family) if family == "directed_cycle"
                 else bidirected_graph(n, edges, family=family))
    else:
        raise ValueError(f"Unknown graph family: {family}")
    if spec.get("extra_directed_edges"):
        added = tuple(tuple(pair) for pair in spec["extra_directed_edges"])
        graph = BenchmarkGraph(graph.n_states, tuple(sorted(set(graph.edges) | set(added))), graph.family,
                               {**graph.metadata, "extra_directed_edges": [list(pair) for pair in added],
                                "intervention": spec.get("intervention", "explicit_observed_edge_addition")})
    return permute_graph(graph, spec["permutation_seed"]) if "permutation_seed" in spec else graph
