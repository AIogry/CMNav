"""Closed-loop goal-difference queries with explicit reference-state semantics.

The current state's true outgoing action set is provided by the diagnostic
environment. Each selected action is executed in that graph and observed again.
This does not claim to simulate continuous-latent GCML imagination.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph


def rollout_goal_query(graph: BenchmarkGraph, q: np.ndarray, w: np.ndarray,
                       start: int, goal: int, *, reference: str = "current",
                       max_steps: int | None = None, trace: bool = False,
                       oracle_goal_distances: np.ndarray | None = None) -> dict[str, Any]:
    if reference not in {"current", "initial"}:
        raise ValueError("reference must be current or initial")
    if not 0 <= start < graph.n_states or not 0 <= goal < graph.n_states:
        raise ValueError("Invalid query endpoints")
    if max_steps is None:
        max_steps = graph.n_states
    if max_steps < 1 or q.shape[1] != graph.n_states or w.shape != (len(graph.edges), q.shape[0]):
        raise ValueError("Invalid model shape or query budget")
    if oracle_goal_distances is not None and (oracle_goal_distances.shape != (graph.n_states,)
                                             or not np.isfinite(oracle_goal_distances).all()):
        raise ValueError("Oracle distance control needs one finite distance label per state")
    outgoing = graph.outgoing()
    current = start
    nodes, actions, details = [start], [], []
    queries = 0
    fixed = None
    status = "goal_reached" if start == goal else "step_budget_exhausted"
    for _ in range(0 if start == goal else max_steps):
        if fixed is None or reference == "current":
            fixed = w @ (q[:, goal] - q[:, current])
            queries += 1
        if not np.isfinite(fixed).all():
            raise FloatingPointError("Nonfinite goal query scores")
        candidates = outgoing[current]
        if oracle_goal_distances is not None:
            candidates = tuple(action for action in candidates
                               if 0 <= oracle_goal_distances[graph.edges[action][1]] < oracle_goal_distances[current])
        if not candidates:
            status = "oracle_guard_no_progress" if oracle_goal_distances is not None else "no_outgoing_actions"
            break
        action = max(candidates, key=lambda a: (float(fixed[a]), -a))
        if trace:
            details.append({"state": current, "action": action,
                            "reference_state": start if reference == "initial" else current,
                            "outgoing_scores": [[a, float(fixed[a])] for a in candidates]})
        current = graph.edges[action][1]
        actions.append(action)
        nodes.append(current)
        if current == goal:
            status = "goal_reached"
            break
        if current in nodes[:-1]:
            status = "cycle"
            break
    return {"start": start, "goal": goal, "success": status == "goal_reached",
            "status": status, "actions": actions, "nodes": nodes, "steps": len(actions),
            "score_queries": queries, "reference": reference, "trace": details,
            "information": "true_current_outgoing_and_actual_successor_observation"
                + ("+exact_observed_graph_goal_distance" if oracle_goal_distances is not None else ""),
            "oracle_goal_distance_used": oracle_goal_distances is not None,
            "execution": "closed_loop_discrete_graph"}
