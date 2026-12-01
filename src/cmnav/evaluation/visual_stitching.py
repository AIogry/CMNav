"""Privileged audit of associations and observation-index route composition."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cmnav.planning.graph_routes import dijkstra_route


def audit_session_geometry(session):
    positions, rotations = [], []
    for trajectory in session["trajectories"]:
        root = Path(trajectory["path"]).parents[1]
        records = [json.loads(line) for line in (root / "audit" / (trajectory["id"] + ".jsonl")).read_text().splitlines()]
        if len(records) != trajectory["observations"]:
            raise ValueError("Audit and observation counts differ")
        for index, row in enumerate(records):
            if row["observation_index"] != index:
                raise ValueError("Audit ordering is not aligned to observations")
            positions.append(row["position"])
            rotations.append(row["rotation_xyzw"])
    positions, rotations = np.asarray(positions), np.asarray(rotations)
    rotations /= np.maximum(np.linalg.norm(rotations, axis=1, keepdims=True), 1e-12)
    distances = np.linalg.norm(positions[:, None, :] - positions[None, :, :], axis=2)
    angles = np.degrees(2 * np.arccos(np.clip(np.abs(rotations @ rotations.T), 0, 1)))
    identities = np.asarray([row["trajectory"] for row in session["frames"]])
    cross = np.triu(identities[:, None] != identities[None, :], k=1)
    return {"distance": distances, "angle": angles, "cross": cross,
            "state_proxy": (distances <= .2) & (angles <= 30.0001),
            "exact_identity": (distances <= 1e-5) & (angles <= .001),
            "same_place_other_heading": (distances <= .2) & (angles > 30.0001),
            "all_cross_pairs": int(cross.sum())}


def select_precision_threshold(scores, labels, *, precision=.95, minimum_links=5):
    scores, labels = np.asarray(scores), np.asarray(labels, dtype=bool)
    if not len(scores):
        return {"threshold": 2., "selected": 0, "true_positive": 0, "precision": None, "feasible": False}
    order = np.argsort(-scores, kind="stable")
    values, positives = scores[order], np.cumsum(labels[order])
    ends = np.flatnonzero(np.r_[values[:-1] != values[1:], True])
    candidates = []
    for endpoint in ends:
        count, correct = int(endpoint + 1), int(positives[endpoint])
        if count >= minimum_links and correct / count >= precision:
            candidates.append((correct, correct / count, -count, float(values[endpoint])))
    if not candidates:
        return {"threshold": float(scores.max()) + 1e-6, "selected": 0, "true_positive": 0,
                "precision": None, "feasible": False}
    correct, achieved, negative_count, threshold = max(candidates)
    return {"threshold": threshold, "selected": -negative_count, "true_positive": correct,
            "precision": achieved, "feasible": True}


def association_metrics(pairs, scores, geometry, checksums, threshold):
    first, second = pairs[:, 0], pairs[:, 1]
    positive = geometry["state_proxy"][first, second]
    exact = geometry["exact_identity"][first, second]
    duplicate = np.asarray([checksums[source] == checksums[target] for source, target in pairs])
    selected = np.asarray(scores) >= threshold
    correct = int(np.count_nonzero(selected & positive))
    total_positive = int(np.count_nonzero(geometry["cross"] & geometry["state_proxy"]))
    selected_count = int(selected.sum())
    return {"candidates": len(pairs), "candidate_true_pairs": int(positive.sum()),
            "all_cross_true_pairs": total_positive, "candidate_recall_ceiling": float(positive.sum() / max(1, total_positive)),
            "selected": selected_count, "true_positive": correct, "false_positive": selected_count - correct,
            "precision": correct / selected_count if selected_count else None,
            "recall_all_cross_pairs": correct / total_positive if total_positive else None,
            "selected_exact_identity": int(np.count_nonzero(selected & exact)),
            "selected_geometric_but_not_exact": int(np.count_nonzero(selected & positive & ~exact)),
            "duplicate_candidates": int(duplicate.sum()),
            "duplicate_correct_selected": int(np.count_nonzero(selected & positive & duplicate)),
            "nonidentical_true_candidates": int(np.count_nonzero(positive & ~duplicate)),
            "nonidentical_true_selected": int(np.count_nonzero(selected & positive & ~duplicate)),
            "different_heading_same_place_candidates": int(np.count_nonzero(geometry["same_place_other_heading"][first, second])),
            "threshold": float(threshold), "truth": "position<=0.2m_and_orientation<=30deg_proxy;not_physical_execution"}


def composition_queries(session, suite_path):
    suite_path = Path(suite_path)
    evidence = json.loads((suite_path.parent / "audit/mechanism_evidence.json").read_text())
    queries = []
    for task_id, record in sorted(evidence.items()):
        queries.append({"id": task_id, "start": session["identities"][tuple(record["start"])],
                        "goal": session["identities"][tuple(record["goal_reference"])],
                        "original_sources": record["source_runs"], "original_label": record["label"]})
    return queries


def evaluate_composition(session, pairs, selected, geometry, queries):
    edges = [(int(source), int(target)) for source, _, target in session["transitions"]]
    costs = [1.] * len(edges)
    supported = [True] * len(edges)
    for source, target in pairs[np.asarray(selected, dtype=bool)]:
        edges.extend([(int(source), int(target)), (int(target), int(source))])
        costs.extend([0., 0.])
        supported.extend([bool(geometry["exact_identity"][source, target])] * 2)
    rows = []
    for query in queries:
        route = dijkstra_route(len(session["frames"]), edges, costs, query["start"], query["goal"])
        actions = route["actions"]
        certified = actions is not None and all(supported[action] for action in actions)
        rows.append({**query, "route_found": actions is not None, "all_links_exact_pose": certified,
                     "action_cost": route["cost"], "unsupported_identity_hypotheses":
                     sum(not supported[action] for action in actions) if actions is not None else None,
                     "nodes": [query["start"]] + [edges[action][1] for action in (actions or [])],
                     "graph_expansions": route["expansions"]})
    return {"queries": rows, "tasks": len(rows), "routes_found": sum(row["route_found"] for row in rows),
            "routes_with_only_exact_pose_links": sum(row["all_links_exact_pose"] for row in rows),
            "protocol": "offline_exact_observation_index_queries;goal_reference_frame_common_to_all_methods;not_PointNav_success",
            "physical_navigation_executed": False,
            "association_edges": "hypothesized_zero_cost_identity;approximate_matches_not_certified_motion"}
