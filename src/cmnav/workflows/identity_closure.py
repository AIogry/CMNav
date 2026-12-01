"""Fixed-observation planning as additional exact-pose identities are revealed."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.study_graphs import make_query_splits
from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def execute_scores(states, edges, costs, inverse, start, goal, reference):
    outgoing = [[] for _ in range(states)]
    for action, (source, _) in enumerate(edges):
        outgoing[source].append(action)
    current, nodes, actions = start, [start], []
    held = inverse[:, goal] - inverse[:, start]
    for _ in range(2 * states):
        if current == goal:
            break
        legal = outgoing[current]
        if not legal:
            break
        scores = held if reference == "initial" else inverse[:, goal] - inverse[:, current]
        action = legal[int(np.argmax(scores[legal]))]
        actions.append(action)
        current = edges[action][1]
        if current in nodes:
            nodes.append(current)
            break
        nodes.append(current)
    return {"start": start, "goal": goal, "success": current == goal, "nodes": nodes, "actions": actions,
            "physical_action_cost": float(sum(costs[action] for action in actions)),
            "identity_hops": sum(costs[action] == 0 for action in actions)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    raw = json.loads(Path(protocol["graph"]).read_text())
    states = len(raw["nodes"])
    base_edges = [(edge["from"], edge["to"]) for edge in raw["edges"]]
    base_costs = [edge["cost"] for edge in raw["edges"]]
    if len(set(base_edges)) != len(base_edges):
        raise ValueError("Source memory edges are not unique")
    positions = np.asarray([node["position"] for node in raw["nodes"]])
    rotations = np.asarray([node["rotation_xyzw"] for node in raw["nodes"]])
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    angles = np.degrees(2 * np.arccos(np.clip(np.abs(rotations @ rotations.T), 0, 1)))
    exact = np.triu((distance <= 1e-5) & (angles <= .001), k=1)
    existing = set(base_edges)
    candidates = [(int(first), int(second)) for first, second in np.argwhere(exact)
                  if (int(first), int(second)) not in existing and (int(second), int(first)) not in existing]
    generator = np.random.default_rng(protocol["identity_seed"])
    generator.shuffle(candidates)
    graph = BenchmarkGraph(states, tuple(base_edges), "raw_observation_identity_memory")
    splits, _ = make_query_splits(graph, seed=protocol["task_seed"], counts={"test": protocol["queries"]})
    atomic_write_json(args.output / "queries.json", {"queries": splits["test"], "source_sha256": sha256_file(Path(protocol["graph"])),
        "sampling": "fixed_reachable_observation_pairs_on_baseline_memory_before_adding_any_new_identity",
        "physical_goal_semantics": "same_raw_observation_target_in_all_conditions"})
    rows, started = [], perf_counter()
    for fraction in protocol["fractions"]:
        chosen = candidates[:round(len(candidates) * fraction)]
        edges = base_edges + [edge for first, second in chosen for edge in ((first, second), (second, first))]
        costs = base_costs + [0] * (2 * len(chosen))
        incidence = np.zeros((states, len(edges)))
        for action, (source, target) in enumerate(edges):
            incidence[source, action], incidence[target, action] = -1., 1.
        setup = perf_counter()
        solver = NonnegativeDisplacementInverse(incidence)
        inverse = (solver.operator.T / solver.singular) @ solver.basis.T
        setup_seconds = perf_counter() - setup
        result = {"fraction": fraction, "states": states, "edges": len(edges), "added_identity_pairs": len(chosen),
                  "setup_seconds": setup_seconds, "methods": {}}
        for reference in ("current", "initial"):
            tasks = [execute_scores(states, edges, costs, inverse, start, goal, reference) for start, goal in splits["test"]]
            result["methods"]["linear_" + reference] = {"successes": sum(task["success"] for task in tasks), "tasks": tasks}
        flow_tasks = []
        outgoing = [[] for _ in range(states)]
        for action, (source, _) in enumerate(edges):
            outgoing[source].append(action)
        for start, goal in splits["test"]:
            displacement = np.zeros(states)
            displacement[start], displacement[goal] = -1., 1.
            solved = solver.solve(displacement, tolerance=1e-7, max_iterations=protocol["flow_iterations"])
            values = solved.pop("flow")
            solved.pop("dual_state")
            current, nodes, actions = start, [start], []
            if solved["converged"]:
                for _ in range(states):
                    if current == goal:
                        break
                    legal = [action for action in outgoing[current] if values[action] > 1e-6]
                    if not legal:
                        break
                    action = max(legal, key=lambda index: (values[index], -index))
                    actions.append(action)
                    current = edges[action][1]
                    if current in nodes:
                        nodes.append(current)
                        break
                    nodes.append(current)
            flow_tasks.append({"start": start, "goal": goal, "success": current == goal, "nodes": nodes, "actions": actions,
                               "physical_action_cost": float(sum(costs[action] for action in actions)), "solve": solved})
        result["methods"]["nonnegative_initial"] = {"successes": sum(task["success"] for task in flow_tasks), "tasks": flow_tasks}
        atomic_write_json(args.output / f"fraction_{fraction:g}.json", {**result, "edges": edges, "costs": costs})
        rows.append({**{key: value for key, value in result.items() if key != "methods"},
                     "successes": {key: value["successes"] for key, value in result["methods"].items()}})
        print(json.dumps(rows[-1]), flush=True)
    atomic_write_json(args.output / "summary.json", {"schema": "cmnav.exact_identity_closure_study.v1", "status": "completed",
        "rows": rows, "queries": len(splits["test"]), "candidate_identity_pairs": len(candidates),
        "elapsed_seconds": perf_counter() - started, "post_hoc": True,
        "scope": "ideal_identity_encoding_and_calibrated_inverse;no_neural_training;true_pose_supplies_added_identity_connections",
        "information_control": "fixed_observation_nodes_goals_Q_and_actual_action_edges;only_correct_identity_links_added",
        "cost_note": "movement_cost_one_identity_cost_zero;linear_and_flow_queries_minimize_unweighted_energy_not_physical_shortest_path"})
    return 0


def policy_reachability(inverse, states, edges, *, rounding=None, goal_sets=None):
    if rounding is not None:
        inverse = np.round(inverse, rounding)
    policies = np.full((states, states), -1, dtype=np.int64)
    margins = np.full((states, states), np.inf)
    outgoing = [[] for _ in range(states)]
    for action, (source, _) in enumerate(edges):
        outgoing[source].append(action)
    for source, legal in enumerate(outgoing):
        if not legal:
            continue
        scores = inverse[legal] - inverse[legal, source][:, None]
        chosen = np.argmax(scores, axis=0)
        policies[source] = np.asarray([edges[action][1] for action in legal])[chosen]
        if len(legal) > 1:
            ordered = np.sort(scores, axis=0)
            margins[source] = ordered[-1] - ordered[-2]
    successful = np.eye(states, dtype=bool) if goal_sets is None else np.asarray(goal_sets, dtype=bool).copy()
    for goal in range(states):
        reverse = [[] for _ in range(states)]
        for source, target in enumerate(policies[:, goal]):
            if not successful[source, goal] and target >= 0:
                reverse[target].append(source)
        queue = deque(np.flatnonzero(successful[:, goal]).tolist())
        while queue:
            target = queue.popleft()
            for source in reverse[target]:
                if not successful[source, goal]:
                    successful[source, goal] = True
                    queue.append(source)
    return successful, policies, margins


def exhaustive_main(argv=None):
    from cmnav.analysis.two_track_audit import independent_distances
    parser = argparse.ArgumentParser(description="Exhaustive fixed-cohort check of identity-closure effects")
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    baseline = json.loads((args.source_run / "fraction_0.json").read_text())
    states = baseline["states"]
    protocol = json.loads((args.source_run / "protocol.json").read_text())
    raw = json.loads(Path(protocol["graph"]).read_text())
    positions = np.asarray([node["position"] for node in raw["nodes"]])
    rotations = np.asarray([node["rotation_xyzw"] for node in raw["nodes"]])
    rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
    same_pose = ((np.linalg.norm(positions[:, None] - positions[None, :], axis=2) <= 1e-5) &
                 (np.degrees(2 * np.arccos(np.clip(np.abs(rotations @ rotations.T), 0, 1))) <= .001))
    parent = list(range(states))
    def representative(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    for first, second in np.argwhere(np.triu(same_pose, k=1)):
        left, right = representative(int(first)), representative(int(second))
        parent[max(left, right)] = min(left, right)
    representatives = sorted({representative(node) for node in range(states)})
    identifiers = {node: index for index, node in enumerate(representatives)}
    mapping = np.asarray([identifiers[representative(node)] for node in range(states)])
    exact_goal_sets = mapping[:, None] == mapping[None, :]
    if not np.array_equal(exact_goal_sets, same_pose):
        raise AssertionError("Tolerance links are not an equivalence relation; exact merging is not justified")
    distances = independent_distances(states, baseline["edges"])
    eligible = np.zeros((states, states), dtype=bool)
    for source, targets in enumerate(distances):
        for target in targets:
            if source != target:
                eligible[source, target] = True
    rows = []
    for path in sorted(args.source_run.glob("fraction_*.json")):
        result = json.loads(path.read_text())
        edges = result["edges"]
        incidence = np.zeros((states, len(edges)))
        for action, (source, target) in enumerate(edges):
            incidence[source, action], incidence[target, action] = -1., 1.
        solver = NonnegativeDisplacementInverse(incidence)
        inverse = (solver.operator.T / solver.singular) @ solver.basis.T
        successful, policies, margins = policy_reachability(inverse, states, edges)
        rounded, _, _ = policy_reachability(inverse, states, edges, rounding=9)
        physical, _, _ = policy_reachability(inverse, states, edges, goal_sets=exact_goal_sets)
        if edges[:len(baseline["edges"])] != baseline["edges"] or result["costs"][:len(baseline["costs"])] != baseline["costs"]:
            raise AssertionError("Closure changed a baseline action")
        if any(not same_pose[source, target] for source, target in edges[len(baseline["edges"]):]):
            raise AssertionError("Closure added a non-identity relationship")
        sample_checks = []
        for task in result["methods"]["linear_current"]["tasks"]:
            actual = execute_scores(states, edges, result["costs"], inverse, task["start"], task["goal"], "current")
            if actual["success"] != task["success"] or actual["success"] != bool(successful[task["start"], task["goal"]]):
                raise AssertionError("Exhaustive policy evaluation differs from explicit rollout")
            sample_checks.append([task["start"], task["goal"]])
        examples = []
        for start, goal in np.argwhere(eligible & ~successful)[:200]:
            current, visited, sequence = int(start), {}, []
            while current >= 0 and current not in visited and current != goal:
                visited[current] = len(sequence)
                sequence.append(current)
                current = int(policies[current, goal])
            cycle = sequence[visited[current]:] if current in visited else []
            minimum_margin = min((float(margins[node, goal]) for node in cycle), default=0.)
            examples.append({"start": int(start), "goal": int(goal), "cycle": cycle,
                             "minimum_cycle_choice_margin": minimum_margin if np.isfinite(minimum_margin) else None})
        examples.sort(key=lambda row: row["minimum_cycle_choice_margin"] or 0., reverse=True)
        np.savez_compressed(args.output / (path.stem + "_reachability.npz"), eligible=eligible,
                            successful=successful, rounded_successful=rounded, physical_goal_successful=physical)
        row = {"fraction": result["fraction"], "baseline_reachable_pairs": int(eligible.sum()),
               "linear_current_successes": int(np.count_nonzero(eligible & successful)),
               "linear_current_failures": int(np.count_nonzero(eligible & ~successful)),
               "rounded_query_successes": int(np.count_nonzero(eligible & rounded)),
               "physical_goal_set_successes": int(np.count_nonzero(eligible & physical)),
               "rollout_checks": len(sample_checks), "examples": examples[:5],
               "source_sha256": sha256_file(path)}
        rows.append(row)
        print(json.dumps({key: value for key, value in row.items() if key != "examples"}), flush=True)
    quotient_edges = sorted({(int(mapping[edge["from"]]), int(mapping[edge["to"]])) for edge in raw["edges"]
                             if edge["kind"] == "actual_action" and mapping[edge["from"]] != mapping[edge["to"]]})
    quotient_incidence = np.zeros((len(representatives), len(quotient_edges)))
    for action, (source, target) in enumerate(quotient_edges):
        quotient_incidence[source, action], quotient_incidence[target, action] = -1., 1.
    quotient_inverse = np.linalg.pinv(quotient_incidence, rcond=1e-10)
    quotient_success, _, _ = policy_reachability(quotient_inverse, len(representatives), quotient_edges)
    lifted = quotient_success[np.ix_(mapping, mapping)]
    quotient = {"states": len(representatives), "edges": len(quotient_edges),
                "baseline_raw_query_pairs": int(eligible.sum()),
                "successes_on_same_raw_query_pairs": int(np.count_nonzero(eligible & lifted)),
                "scope": "contract_all_exact_pose_aliases;same_physical_endpoints;orthogonal_encoding_of_equivalence_classes;no_training"}
    np.savez_compressed(args.output / "exact_pose_quotient.npz", raw_to_merged=mapping, edges=np.asarray(quotient_edges),
                        inverse=quotient_inverse, successful=quotient_success)
    atomic_write_json(args.output / "summary.json", {"schema": "cmnav.identity_closure_exhaustive.v1", "status": "completed",
        "rows": rows, "scope": "all_ordered_baseline_reachable_pairs_on_one_known_memory_graph;not_statistical_generalization",
        "exact_pose_quotient": quotient,
        "policy": "goal_conditioned_current_reference_exact_inverse_greedy;goal_is_absorbing",
        "numerics": "float64_SVD_and_separate_9_decimal_rounding_sensitivity;not_symbolic_proof"})
    return 0


def position_goal_main(argv=None):
    parser = argparse.ArgumentParser(description="Separate exact-view failures from position-only arrival failures")
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--goal-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    protocol = json.loads((args.source_run / "protocol.json").read_text())
    raw = json.loads(Path(protocol["graph"]).read_text())
    positions = np.asarray([node["position"] for node in raw["nodes"]])
    pair_distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    eligible = np.load(args.goal_audit / "fraction_0_reachability.npz")["eligible"]
    distant = eligible & (pair_distance > 1.)
    records = []
    for path in sorted(args.source_run.glob("fraction_*.json")):
        source = json.loads(path.read_text())
        states, edges = source["states"], source["edges"]
        incidence = np.zeros((states, len(edges)))
        for action, (start, target) in enumerate(edges):
            incidence[start, action], incidence[target, action] = -1., 1.
        solver = NonnegativeDisplacementInverse(incidence)
        inverse = (solver.operator.T / solver.singular) @ solver.basis.T
        row = {"fraction": source["fraction"], "all_eligible": int(eligible.sum()), "initial_distance_over_1m": int(distant.sum())}
        for name, tolerance in (("exact_position", 1e-5), ("position_radius_0p2", .2)):
            successful, _, _ = policy_reachability(inverse, states, edges, goal_sets=pair_distance <= tolerance)
            row[name] = {"successes": int(np.count_nonzero(eligible & successful)),
                         "distant_start_successes": int(np.count_nonzero(distant & successful))}
        records.append(row)
        print(json.dumps(row), flush=True)
    quotient = np.load(args.goal_audit / "exact_pose_quotient.npz")
    mapping, edges, inverse = quotient["raw_to_merged"], quotient["edges"].tolist(), quotient["inverse"]
    representatives = [int(np.flatnonzero(mapping == index)[0]) for index in range(inverse.shape[1])]
    quotient_distance = pair_distance[np.ix_(representatives, representatives)]
    quotient_result = {}
    final_successful = final_policy = final_margins = None
    for name, tolerance in (("exact_position", 1e-5), ("position_radius_0p2", .2)):
        successful, policy, margins = policy_reachability(inverse, len(representatives), edges, goal_sets=quotient_distance <= tolerance)
        lifted = successful[np.ix_(mapping, mapping)]
        quotient_result[name] = {"successes": int(np.count_nonzero(eligible & lifted)),
                                 "distant_start_successes": int(np.count_nonzero(distant & lifted))}
        final_successful, final_policy, final_margins = successful, policy, margins
    failures = np.argwhere(distant & ~final_successful[np.ix_(mapping, mapping)])
    examples = []
    for raw_start, raw_goal in failures:
        start, goal = int(mapping[raw_start]), int(mapping[raw_goal])
        current, visited, trace = start, {}, []
        while current >= 0 and current not in visited:
            visited[current] = len(trace)
            trace.append(current)
            current = int(final_policy[current, goal])
        cycle = trace[visited[current]:] if current in visited else []
        margin = min((float(final_margins[node, goal]) for node in cycle), default=0.)
        examples.append({"raw_start": int(raw_start), "raw_goal": int(raw_goal), "start": start, "goal": goal,
            "cycle": cycle, "minimum_margin": margin if np.isfinite(margin) else None,
            "minimum_visited_goal_distance_m": float(quotient_distance[trace, goal].min())})
    far_examples = sorted((row for row in examples if row["minimum_visited_goal_distance_m"] > 1.),
                          key=lambda row: row["minimum_margin"] or 0., reverse=True)
    closest = np.asarray([row["minimum_visited_goal_distance_m"] for row in examples])
    atomic_write_json(args.output / "failure_distance_audit.json", {
        "failed_raw_pairs": len(examples), "never_within_1m": len(far_examples),
        "minimum_distance_quantiles_m": np.quantile(closest, [0, .25, .5, .75, 1]).tolist() if len(closest) else [],
        "selected_far_examples": far_examples[:5],
        "selection": "all_failed_pairs_with_initial_distance_over_1m;rank_never_within_1m_cases_by_cycle_margin"})
    if far_examples:
        from cmnav.planning.graph_routes import breadth_first_routes
        example, primitive = far_examples[0], {}
        for record in raw["edges"]:
            if record["kind"] == "actual_action":
                pair = (int(mapping[record["from"]]), int(mapping[record["to"]]))
                primitive.setdefault(pair, set()).add(record["action"])
        choices = []
        for source in example["cycle"]:
            scores = inverse[:, example["goal"]] - inverse[:, source]
            legal = [index for index, edge in enumerate(edges) if edge[0] == source]
            selected = max(legal, key=lambda index: scores[index])
            for action in legal:
                target = edges[action][1]
                routes = breadth_first_routes(len(representatives), edges, target)
                choices.append({"source": source, "target": target, "selected": action == selected,
                    "score": float(scores[action]), "primitive": sorted(primitive[(source, target)]),
                    "remaining_shortest_steps": len(routes[example["goal"]]) if example["goal"] in routes else None})
        atomic_write_json(args.output / "far_cycle_choices.json", {"example": example, "choices": choices,
            "scope": "full_graph_scores;goal_more_than_1m_away_throughout_actual_greedy_path"})
    atomic_write_json(args.output / "summary.json", {"schema": "cmnav.identity_position_goal_audit.v1", "status": "completed",
        "rows": records, "exact_pose_quotient": quotient_result,
        "scope": "same_ideal_policy;change_absorbing_goal_set_for_audit_only;orientation_free_XYZ_arrival",
        "not_PointNav_success": "No geodesic radius check, STOP action or simulator execution; Euclidean tolerance is an audit proxy"})
    return 0
