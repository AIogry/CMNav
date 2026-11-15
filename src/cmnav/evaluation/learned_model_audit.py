"""Goal-independent census of a learned discrete transition model.

Observed graph labels are used only by this auditor, never returned to a
planner to repair its predictions. Independent direct float64 distances help
separate prediction errors from numerical prototype-retrieval errors.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

import torch

from cmnav.data.graph_benchmarks import BenchmarkGraph


@torch.no_grad()
def audit_learned_model(model, graph: BenchmarkGraph, *, threshold: float = .5,
                        radius: float = .1, margin: float = .1) -> dict[str, Any]:
    if model.n_states != graph.n_states or tuple(model.edges) != graph.edges:
        raise ValueError("Audit graph and learned action vocabulary differ")
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1 or radius <= 0:
        raise ValueError("Invalid audit thresholds")
    outgoing = graph.outgoing()
    q64 = model.Q.double()
    counts: Counter[str] = Counter()
    rows = []
    min_gate_margin = None
    max_prediction_error = 0.
    min_reference_margin = None
    self_retrieval = model.associate_states(model.Q, radius=radius, margin=margin)
    for state, retrieval in enumerate(self_retrieval):
        counts["prototype_self_correct"] += int(retrieval["associated"] and retrieval["node"] == state)
    for source in range(graph.n_states):
        scores = model.G @ model.Q[:, source]
        if not bool(torch.isfinite(scores).all().item()):
            raise FloatingPointError("Nonfinite availability readout during census")
        expected = set(outgoing[source])
        predicted = set((scores >= threshold).nonzero(as_tuple=False).flatten().cpu().tolist())
        counts["gate_false_positive"] += len(predicted - expected)
        counts["gate_false_negative"] += len(expected - predicted)
        counts["exact_gate_states"] += int(predicted == expected)
        labels = torch.zeros_like(scores, dtype=torch.bool)
        if expected:
            labels[list(expected)] = True
        signed_margin = torch.where(labels, scores - threshold, threshold - scores)
        gate_margin = float(signed_margin.min().item())
        min_gate_margin = gate_margin if min_gate_margin is None else min(min_gate_margin, gate_margin)
        row = {"state": source, "expected_actions": sorted(expected), "predicted_actions": sorted(predicted),
               "false_positive_actions": sorted(predicted - expected), "false_negative_actions": sorted(expected - predicted),
               "minimum_gate_margin": gate_margin, "observed_transitions": []}
        actions = sorted(expected)
        if actions:
            latent = model.Q[:, source, None] + model.V[:, actions]
            associations = model.associate_states(latent, radius=radius, margin=margin)
            for column, (action, association) in enumerate(zip(actions, associations)):
                target = graph.edges[action][1]
                distances = torch.norm(q64 - latent[:, column, None].double(), dim=0)
                nearest = torch.topk(distances, min(2, graph.n_states), largest=False)
                reference_id = int(nearest.indices[0].item())
                first = float(nearest.values[0].item())
                second = float(nearest.values[1].item()) if graph.n_states > 1 else None
                reference_margin = (second - first) / max(second, 1e-12) if second is not None else 1.
                reference_associated = first <= radius and reference_margin >= margin
                correct = association["associated"] and association["node"] == target
                reference_correct = reference_associated and reference_id == target
                prediction_error = float(distances[target].item())
                max_prediction_error = max(max_prediction_error, prediction_error)
                min_reference_margin = reference_margin if min_reference_margin is None else min(min_reference_margin, reference_margin)
                counts["observed_actions_checked"] += 1
                counts["runtime_correct_targets"] += int(correct)
                counts["runtime_rejected_targets"] += int(not association["associated"])
                counts["runtime_wrong_targets"] += int(association["associated"] and association["node"] != target)
                counts["reference_correct_targets"] += int(reference_correct)
                counts["retrieval_id_disagreements"] += int(reference_id != association["node"])
                counts["retrieval_acceptance_disagreements"] += int(reference_associated != association["associated"])
                row["observed_transitions"].append({
                    "action": action, "true_target": target, "runtime": association,
                    "prediction_error_to_true_target": prediction_error,
                    "float64_reference": {"node": reference_id, "nearest_distance": first,
                                          "second_distance": second, "margin": reference_margin,
                                          "associated": reference_associated},
                    "runtime_correct": correct, "reference_correct": reference_correct})
        rows.append(row)
    separation = torch.pdist(q64.T)
    complete = (counts["exact_gate_states"] == graph.n_states
                and counts["runtime_correct_targets"] == len(graph.edges)
                and counts["prototype_self_correct"] == graph.n_states)
    return {"schema": "cmnav.learned_model_census.v1", "states": graph.n_states, "actions": len(graph.edges),
            "counts": dict(counts), "matches_observed_graph_under_tested_retrieval": complete,
            "minimum_gate_margin": min_gate_margin, "maximum_prediction_error_l2": max_prediction_error,
            "minimum_reference_margin": min_reference_margin,
            "minimum_state_separation_float64": float(separation.min().item()),
            "thresholds": {"affordance": threshold, "association_radius": radius, "association_margin": margin},
            "information": "observed labels used solely for post-hoc exhaustive one-step audit; no goals",
            "scope": "known state prototypes and observed actions; not arbitrary off-manifold latents or unseen states",
            "numerical_reference": "direct subtraction and L2 in float64 from float32 prediction; does not alter the planner",
            "states_detail": rows, "self_retrieval": self_retrieval}
