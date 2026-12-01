"""Online macro failure constraints, with actual accumulated execution cost."""
from __future__ import annotations

from collections import Counter
from time import perf_counter

from cmnav.evaluation.partitioned_cml import evaluate_partitioned_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner


def constrained_interface(interface, high_model, blocked):
    keep = [index for index in range(len(interface["macros"])) if index not in blocked]
    macros = [{**interface["macros"][source], "action": target} for target, source in enumerate(keep)]
    edges = [interface["edges"][index] for index in keep]
    updated = {**interface, "macros": macros, "edges": edges,
               "stats": {**interface["stats"], "macro_actions": len(edges)}}
    if not edges:
        return updated, None
    model = GenerativeCognitiveMapLearner(high_model.n_states, edges, dimension=high_model.dimension,
        seed=high_model.seed, device=high_model.device, reference_metadata=high_model.reference_metadata)
    model.Q = high_model.Q.clone()
    model.V = high_model.V[:, keep].clone()
    model.W = high_model.W[keep].clone()
    model.G = high_model.G[keep].clone()
    return updated, model


def evaluate_interface_feedback(graph, interface, global_model, local_models, high_model, *, start, goal,
                                planner, feedback, max_attempts=4, seed=0):
    started = perf_counter()
    current, blocked, nodes, actions, attempts = start, set(), [start], [], []
    totals = Counter()
    status = "not_started"
    for attempt_index in range(max_attempts if feedback else 1):
        active_interface, active_high = constrained_interface(interface, high_model, blocked) if blocked else (interface, high_model)
        settings = {"reference": "current", "attachment_mode": "reachable_nearest",
                    "max_graph_steps": max(0, 4 * graph.n_states - len(actions)),
                    "max_model_decisions": max(0, 16 * graph.n_states - totals["model_decisions"]),
                    "gcml_candidates": 1, "noise_scale": 0., "association_radius": .1}
        result = evaluate_partitioned_task(graph, active_interface, global_model, local_models, active_high,
            start=current, goal=goal, controller="regional", high_method=planner, config=settings, seed=seed + attempt_index)
        nodes.extend(result["nodes"][1:])
        actions.extend(result["actions"])
        totals.update(result["counts"])
        current, status = nodes[-1], result["status"]
        blocked_action = None
        if feedback and not result["success"] and result["failure_stage"] == "macro_execution":
            failed_queries = [query for query in result["queries"] if query["status"] != "arrived"]
            if failed_queries:
                query = failed_queries[-1]
                blocked_action = next((index for index, record in enumerate(interface["macros"])
                    if record["kind"] == "local" and record["source_node"] == query["start"] and record["target_node"] == query["goal"]), None)
        attempts.append({"attempt": attempt_index, "blocked_before": sorted(blocked),
                         "new_failed_macro_constraint": blocked_action, "result": result})
        if result["success"] or blocked_action is None or blocked_action in blocked:
            break
        blocked.add(blocked_action)
    if any(graph.edges[action] != (nodes[index], nodes[index + 1]) for index, action in enumerate(actions)):
        raise RuntimeError("Feedback rerouting lost physical graph-state continuity")
    return {"start": start, "goal": goal, "planner": planner, "feedback": feedback,
            "success": current == goal, "status": "goal_reached" if current == goal else status,
            "nodes": nodes, "actions": actions, "graph_steps": len(actions), "counts": dict(totals),
            "attempts": attempts, "blocked_macros": sorted(blocked), "elapsed_seconds": perf_counter() - started,
            "information": "query_local_constraints_from_actual_macro_failures;no_all_macro_probe_or_parameter_training",
            "limitations": "does_not_repair_entry_exit_failures_or_label_successful_high_cycles_as_infeasible"}
