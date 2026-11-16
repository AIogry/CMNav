"""Rank limits and electrical-flow controls for a linear CML inverse map.

These are finite-model diagnostics, not a claim about all CML implementations.
With D = Q B, a one-hot action target is generally not exactly realizable:
min_W ||WD-I||_F^2 = m-rank(D). The minimum-norm solution is D^+.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph


def inverse_geometry(graph: BenchmarkGraph, q: np.ndarray, w: np.ndarray | None = None,
                     *, rcond: float = 1e-10) -> tuple[np.ndarray, dict[str, Any]]:
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != graph.n_states or not np.isfinite(q).all():
        raise ValueError("Q must contain finite state columns matching the graph")
    if not 0 < rcond < 1:
        raise ValueError("rcond must be in (0,1)")
    incidence = graph.incidence()
    difference = q @ incidence
    u, singular, vh = np.linalg.svd(difference, full_matrices=False)
    retained = singular > (rcond * singular[0] if len(singular) else 0.)
    inverse = ((vh[retained].T / singular[retained]) @ u[:, retained].T
               if retained.any() else np.zeros((len(graph.edges), q.shape[0])))
    m = len(graph.edges)
    projector = inverse @ difference
    residual = projector - np.eye(m)
    b_inverse = np.linalg.pinv(incidence, rcond=rcond)
    rank = int(retained.sum())
    centering = np.eye(graph.n_states) - np.ones((graph.n_states, graph.n_states)) / graph.n_states
    details: dict[str, Any] = {
        "dimension": q.shape[0], "states": graph.n_states, "directed_actions": m,
        "difference_rank": rank, "incidence_rank": int(np.linalg.matrix_rank(incidence)),
        "rcond": rcond, "singular_values": singular.tolist(),
        "one_hot_inverse_mse_floor": (m - rank) / m ** 2,
        "minimum_norm_inverse_mse": float(np.mean(residual ** 2)),
        "projector_idempotence_max_error": float(np.max(np.abs(projector @ projector - projector))),
        "electrical_query_max_error": float(np.max(np.abs((inverse @ q - b_inverse) @ centering))),
        "scope": "linear_inverse_over_all_observed_transitions_with_unit_weights",
        "rank_floor_mean_over": "all_m_squared_action_target_entries",
    }
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        if w.shape != inverse.shape or not np.isfinite(w).all():
            raise ValueError("W dimensions or values do not match Q and graph")
        details["original_inverse_mse"] = float(np.mean((w @ difference - np.eye(m)) ** 2))
        details["original_excess_over_floor"] = details["original_inverse_mse"] - details["one_hot_inverse_mse_floor"]
        details["original_query_difference_rms"] = float(np.sqrt(np.mean(((w - inverse) @ q @ centering) ** 2)))
    return inverse, details


def parallel_route_prediction(branches: int, length: int) -> dict[str, Any]:
    """Analytic scores for duplicated directed actions (half physical current)."""
    denominator = 2 * (branches + 2 * length)
    bridge = length / denominator
    branch = (branches + length) / (branches * denominator)
    return {"hub_bridge_score": bridge, "hub_branch_score": branch,
            "strict_cycle_predicted": branches * length > branches + length,
            "strict_choice_margin": bridge - branch}


def compare_restricted_inverse(graph: BenchmarkGraph, region, start: int, goal: int):
    """Keep the state encoding fixed and distinguish masking from refitting."""
    from cmnav.planning.goal_queries import rollout_goal_query
    region = set(region)
    if start not in region or goal not in region:
        raise ValueError("Query must stay within the selected region")
    action_ids = [a for a, (s, t) in enumerate(graph.edges) if s in region and t in region]
    restricted = BenchmarkGraph(graph.n_states, tuple(graph.edges[a] for a in action_ids), "induced_region")
    q = np.eye(graph.n_states)
    full_inverse = np.linalg.pinv(graph.incidence(), rcond=1e-10)
    global_inverse = full_inverse[action_ids]
    local_inverse = np.linalg.pinv(restricted.incidence(), rcond=1e-10)
    records = {}
    for name, inverse in (("masked_global", global_inverse), ("local_refit", local_inverse)):
        for reference in ("current", "initial"):
            records[name+"_"+reference] = rollout_goal_query(restricted, q, inverse, start, goal,
                reference=reference, trace=True)
    return {"graph": graph.to_dict(), "region_nodes": sorted(region), "query": [start, goal],
            "restricted_edges": [list(e) for e in restricted.edges], "global_action_ids": action_ids,
            "fixed_scores": {"masked_global": (global_inverse@(q[:, goal]-q[:, start])).tolist(),
                             "local_refit": (local_inverse@(q[:, goal]-q[:, start])).tolist()},
            "tasks": records,
            "unrestricted_global": {reference: rollout_goal_query(graph, q, full_inverse, start, goal,
                reference=reference, trace=True) for reference in ("current", "initial")},
            "scope": "exact_identity_encoding_and_inverse;structural_region_restriction_control;not_learned_model_performance"}
