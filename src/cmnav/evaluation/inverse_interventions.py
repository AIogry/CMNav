"""Crossed W/V/G interventions on the existing continuous-latent GCML planner."""
from __future__ import annotations

from collections import Counter
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.evaluation.gcml_diagnostics import audit_graph_actions


def _validate_condition(condition: dict[str, Any], *, search: bool = False) -> str:
    allowed = {"name", "W", "V", "G", "reference", "gate_repair"} | ({"ordering", "ordering_seed", "transition_budget"} if search else {"noise_scale", "projection"})
    if set(condition) - allowed or any(type(condition[key]) is not bool for key in ("W", "V", "G") if key in condition):
        raise ValueError("Unknown intervention field or non-boolean tensor intervention")
    name = condition.get("name", "")
    if not isinstance(name, str) or not name.replace("_", "").isalnum():
        raise ValueError("Intervention names must be simple identifiers")
    return name


@torch.no_grad()
def apply_inverse_condition(model, graph, originals, fitted, condition):
    for name, value in fitted.items():
        setattr(model, name, value if condition.get(name, False) else originals[name])
    if condition.get("gate_repair"):
        if condition.get("G", False):
            raise ValueError("Gate calibration and selective repair cannot both be active")
        from cmnav.methods.linear_readout import repair_availability_scores
        labels = torch.zeros((model.n_edges, model.n_states), device=model.device)
        for action, (source, _) in enumerate(graph.edges):
            labels[action, source] = 1.
        model.G, metadata = repair_availability_scores(originals["Q"], originals["G"], labels,
                                                       repair=condition["gate_repair"])
        return metadata
    return None


@torch.no_grad()
def inverse_intervention_tensors(model, graph: BenchmarkGraph, inverse: np.ndarray):
    """Prepare explicit frozen-parameter controls without mutating the model."""
    originals = {name: getattr(model, name).clone() for name in ("Q", "V", "W", "G")}
    labels = torch.zeros((model.n_edges, model.n_states), device=model.device)
    for action, (source, _) in enumerate(graph.edges):
        labels[action, source] = 1.
    fitted = {
        "G": (labels.double() @ torch.linalg.pinv(originals["Q"].double(), rtol=1e-10)).float(),
        "V": originals["Q"] @ torch.as_tensor(graph.incidence(), device=model.device, dtype=torch.float32),
        "W": torch.as_tensor(inverse, device=model.device, dtype=torch.float32),
    }
    return originals, fitted


@torch.no_grad()
def evaluate_inverse_interventions(model, graph: BenchmarkGraph, inverse: np.ndarray,
                                   tasks: list[tuple[int, int]], conditions: list[dict[str, Any]],
                                   planning: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    """Keep Q frozen; every intervention is explicitly labelled and reversible.

    Exact V and fitted G use all observed transitions, never evaluation goals.
    All candidates are audited after the original planner makes its selection.
    A GCML query is executed as a complete proposed route; no hidden replanning.
    """
    originals, fitted = inverse_intervention_tensors(model, graph, inverse)
    outgoing = graph.outgoing()
    rows = []
    try:
        for condition in conditions:
            name = _validate_condition(condition)
            repair_metadata = apply_inverse_condition(model, graph, originals, fitted, condition)
            counts: Counter[str] = Counter()
            task_rows = []
            with gzip.open(output / f"{name}.jsonl.gz", "xt", encoding="utf-8") as stream:
                for index, (start, goal) in enumerate(tasks):
                    model.reset_planning_rng(planning["seed"] + index)
                    _, result = model.plan_with_diagnostics(
                        start, goal, outgoing[start], [1.] * len(graph.edges),
                        candidates=planning["candidates"], horizon=planning["horizon_multiplier"] * graph.n_states,
                        noise_scale=condition.get("noise_scale", planning["noise_scale"]),
                        affordance_mode="learned", first_step_affordance_mode="observed_graph",
                        association_radius=planning["association_radius"],
                        latent_projection=condition.get("projection", "none"),
                        noise_schedule="indexed_full", utility_reference=condition.get("reference", "current"))
                    audits = [audit_graph_actions(candidate["actions"], start, goal, graph.edges,
                                                  [1.] * len(graph.edges)) for candidate in result["candidates"]]
                    selected = result["selected_candidate_id"]
                    success = selected is not None and audits[selected]["graph_arrived"]
                    counts["successes"] += int(success)
                    counts["no_plan"] += int(selected is None)
                    counts["selected_invalid"] += int(selected is not None and not audits[selected]["continuous_valid"])
                    counts["false_predicted_arrivals"] += sum(int(c["predicted_arrived"] and not a["graph_arrived"])
                                                             for c, a in zip(result["candidates"], audits))
                    counts["invalid_candidates"] += sum(int(not a["continuous_valid"]) for a in audits)
                    counts["model_transitions"] += result["model_transitions"]
                    for candidate in result["candidates"]:
                        counts["termination_" + candidate["termination"]] += 1
                    task = {"start": start, "goal": goal, "success": success,
                            "selected_candidate_id": selected,
                            "selected_steps": len(result["candidates"][selected]["actions"]) if selected is not None else None,
                            "model_transitions": result["model_transitions"]}
                    task_rows.append(task)
                    stream.write(json.dumps({"task": task, "planning": result, "audits": audits}, allow_nan=False) + "\n")
            row = {"condition": condition, "tasks": len(tasks), "counts": dict(counts),
                   "gate_repair": repair_metadata,
                   "success_rate": counts["successes"] / len(tasks) if tasks else None, "task_results": task_rows,
                   "information": "all_observed_edge_targets_for_V_and_W;all_observed_outgoing_labels_for_G",
                   "candidate_audit_used_for_selection": False}
            rows.append(row)
            print(json.dumps({"intervention": name, "success": f"{counts['successes']}/{len(tasks)}"}), flush=True)
        return rows
    finally:
        for name, value in originals.items():
            setattr(model, name, value)


@torch.no_grad()
def evaluate_model_search(model, graph: BenchmarkGraph, inverse: np.ndarray,
                          tasks: list[tuple[int, int]], conditions: list[dict[str, Any]],
                          output: Path, transition_budget: int) -> list[dict[str, Any]]:
    from cmnav.planning.learned_graph_search import search_learned_graph
    originals, fitted = inverse_intervention_tensors(model, graph, inverse)
    outgoing = graph.outgoing()
    rows = []
    try:
        for condition in conditions:
            condition_name = _validate_condition(condition, search=True)
            repair_metadata = apply_inverse_condition(model, graph, originals, fitted, condition)
            budget = condition.get("transition_budget", transition_budget)
            counts: Counter[str] = Counter()
            records = []
            with gzip.open(output / (condition_name + ".jsonl.gz"), "xt", encoding="utf-8") as stream:
                for start, goal in tasks:
                    result = search_learned_graph(model, start, goal, transition_budget=budget,
                                                  initial_outgoing=outgoing[start],
                                                  utility_reference=condition.get("reference", "current"),
                                                  ordering=condition.get("ordering", "cml"),
                                                  ordering_seed=condition.get("ordering_seed", 0))
                    audit = audit_graph_actions(result["actions"] or [], start, goal, graph.edges, [1.] * len(graph.edges))
                    success = result["actions"] is not None and audit["graph_arrived"]
                    counts["successes"] += int(success)
                    counts[result["status"]] += 1
                    counts["model_transitions"] += result["model_transitions"]
                    counts["expanded_states"] += result["expanded_states"]
                    counts["selected_invalid"] += int(result["actions"] is not None and not audit["continuous_valid"])
                    row = {"start": start, "goal": goal, "success": success, "status": result["status"],
                           "model_transitions": result["model_transitions"], "expanded_states": result["expanded_states"],
                           "steps": len(result["actions"]) if result["actions"] is not None else None}
                    records.append(row)
                    stream.write(json.dumps({"task": row, "planning": result, "audit": audit}, allow_nan=False) + "\n")
            rows.append({"condition": condition, "tasks": len(tasks), "counts": dict(counts), "task_results": records,
                         "gate_repair": repair_metadata,
                         "success_rate": counts["successes"] / len(tasks) if tasks else None,
                         "transition_budget": budget, "exact_goal_distance_used": False})
            print(json.dumps({"learned_search": condition["name"], "success": f"{counts['successes']}/{len(tasks)}"}), flush=True)
    finally:
        for name, value in originals.items():
            setattr(model, name, value)
    return rows
