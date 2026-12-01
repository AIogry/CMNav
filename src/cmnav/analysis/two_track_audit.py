"""Independent route, split, identity and feature checks for paired studies."""
from __future__ import annotations

from collections import Counter, deque
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from cmnav.runtime.artifacts import sha256_file


def execution_prefix(line):
    """Read execution fields and the appended reference tail, excluding dense imagination logs."""
    decoder = json.JSONDecoder()
    position, result = 1, {}
    while position < len(line):
        while line[position].isspace() or line[position] == ',':
            position += 1
        if line[position] == '}':
            return result
        name, position = decoder.raw_decode(line, position)
        while line[position].isspace():
            position += 1
        if line[position] != ':':
            raise ValueError("Malformed execution record")
        position += 1
        while line[position].isspace():
            position += 1
        if name == "high_plan":
            suffix = line.rfind(', "shortest_steps_audit_only":')
            if suffix >= 0:
                result.update(json.loads('{' + line[suffix + 2:].strip()))
            return result
        value, position = decoder.raw_decode(line, position)
        result[name] = value
    raise ValueError("Unterminated execution record")


def route_check(row, edges, distances):
    nodes, actions = row["nodes"], row["actions"] or []
    if len(nodes) != len(actions) + 1 or nodes[0] != row["start"]:
        raise AssertionError("Execution trace has inconsistent initial state or length")
    for index, action in enumerate(actions):
        if not 0 <= action < len(edges) or tuple(edges[action]) != (nodes[index], nodes[index + 1]):
            raise AssertionError("Execution used an unavailable directed edge")
    if bool(nodes[-1] == row["goal"]) != row["success"] or len(actions) != row["graph_steps"]:
        raise AssertionError("Arrival or step count disagrees with actual execution")
    if row.get("shortest_steps_audit_only") != distances[row["start"]][row["goal"]]:
        raise AssertionError("Recorded reference distance differs from independent BFS")


def independent_distances(states, edges):
    adjacency = [[] for _ in range(states)]
    for source, target in edges:
        adjacency[source].append(target)
    result = []
    for start in range(states):
        distances = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for target in adjacency[node]:
                if target not in distances:
                    distances[target] = distances[node] + 1
                    queue.append(target)
        result.append(distances)
    return result


def audit_two_track(run):
    run = Path(run).resolve()
    main = json.loads((run / "adaptive_main/summary.json").read_text())
    controls = json.loads((run / "structure_controls/summary.json").read_text())
    feedback = json.loads((run / "interface_feedback/summary.json").read_text())
    if any(summary["status"] != "completed" for summary in (main, controls, feedback)):
        raise ValueError("Cannot finalize incomplete study sources")
    graphs, distances, split_checks = {}, {}, []
    for path in sorted((run / "adaptive_main").glob("graph_*")):
        graph = json.loads((path / "graph.json").read_text())
        if sha256_file(Path(graph["metadata"]["source_path"])) != graph["metadata"]["source_sha256"]:
            raise AssertionError("An input graph changed after training")
        graph_index = int(path.name.split('_')[-1])
        graphs[graph_index] = graph
        distances[graph_index] = independent_distances(graph["n_states"], graph["edges"])
        primary = json.loads((path / "queries.json").read_text())
        cohorts = {name: {tuple(pair) for pair in values} for name, values in primary["splits"].items()}
        cohorts["control"] = {tuple(pair) for pair in json.loads((run / "structure_controls" / path.name / "queries.json").read_text())["splits"]["test"]}
        cohorts["feedback"] = {tuple(pair) for pair in json.loads((run / "interface_feedback" / path.name / "queries.json").read_text())["splits"]["test"]}
        union = set()
        for name, cohort in cohorts.items():
            if union & cohort:
                raise AssertionError("Primary/control/feedback query leakage")
            union |= cohort
        if union & {tuple(pair) for pair in primary["excluded_pairs"]}:
            raise AssertionError("New study reuses an excluded historical query")
        conversion = json.loads((path / "conversion.json").read_text())
        identity_checks = 0
        if conversion["identity_edges_contracted"]:
            raw = json.loads(Path(graph["metadata"]["source_path"]).read_text())
            certificates = {record["id"]: record for record in raw["identity_certificates"]}
            for edge in raw["edges"]:
                if edge["kind"] != "identity":
                    continue
                certificate = certificates[edge["certificate_id"]]
                first, second = raw["nodes"][edge["from"]], raw["nodes"][edge["to"]]
                endpoints = {tuple(first["raw_index"]), tuple(second["raw_index"])}
                if endpoints != {tuple(certificate["source"]), tuple(certificate["destination"])}:
                    raise AssertionError("Identity edge has the wrong certificate")
                position_error = np.linalg.norm(np.asarray(first["position"]) - second["position"])
                first_rotation, second_rotation = np.asarray(first["rotation_xyzw"]), np.asarray(second["rotation_xyzw"])
                cosine = abs(first_rotation @ second_rotation) / (np.linalg.norm(first_rotation) * np.linalg.norm(second_rotation))
                angle = np.degrees(2 * np.arccos(np.clip(cosine, 0, 1)))
                if position_error > certificate["position_tolerance_m"] or angle > certificate["angle_tolerance_degrees"]:
                    raise AssertionError("Claimed identity is not supported by recorded poses")
                identity_checks += 1
        split_checks.append({"graph": graph_index, "cohort_counts": {key: len(value) for key, value in cohorts.items()},
                             "unique_new_queries": len(union), "certified_identity_edges_rechecked": identity_checks})
    census, trace_count = [], 0
    for stage, summary in (("primary", main), ("controls", controls)):
        for block in summary["blocks"]:
            path = Path(block["file"])
            graph_index = int(next(part for part in Path(block["bank"]).parts if part.startswith("graph_")).split('_')[-1])
            digest = sha256_file(path)
            if digest != block["sha256"]:
                raise AssertionError("Execution archive changed")
            successes, statuses = 0, Counter()
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                count = 0
                for count, line in enumerate(stream, 1):
                    row = execution_prefix(line)
                    route_check(row, graphs[graph_index]["edges"], distances[graph_index])
                    successes += row["success"]
                    statuses[row["status"]] += 1
                    census.append({"stage": stage, "graph": graph_index, "bank": block["bank"], "split": block["split"],
                        "method": block["method"], "condition": block["condition"], "start": row["start"], "goal": row["goal"],
                        "success": row["success"], "status": row["status"], "graph_steps": row["graph_steps"],
                        "shortest_steps": row["shortest_steps_audit_only"]})
            if count != block["tasks"] or successes != block["successes"] or dict(statuses) != block["statuses"]:
                raise AssertionError("Stored summary differs from execution records")
            trace_count += count
    feedback_count = 0
    for block in feedback["blocks"]:
        successes = 0
        with gzip.open(block["file"], "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                route_check(row, graphs[block["graph"]]["edges"], distances[block["graph"]])
                continuous = [row["start"]]
                for attempt in row["attempts"]:
                    if attempt["result"]["start"] != continuous[-1]:
                        raise AssertionError("Feedback reset the actual execution state")
                    continuous.extend(attempt["result"]["nodes"][1:])
                if continuous != row["nodes"]:
                    raise AssertionError("Feedback omitted failed execution costs")
                feedback_count += 1
                successes += row["success"]
        if successes != block["successes"]:
            raise AssertionError("Feedback success summary mismatch")
    features = []
    for path in sorted((run / "visual_features").glob("*/features.json")):
        metadata = json.loads(path.read_text())
        matrix = np.load(path.parent / "features.npz")["features"]
        if len(metadata["image_sha256"]) != len(metadata["frames"]):
            raise AssertionError("Incomplete RGB source identity list")
        if matrix.shape != (len(metadata["frames"]), 384) or not np.isfinite(matrix).all():
            raise AssertionError("Invalid visual features")
        if not np.allclose(np.linalg.norm(matrix, axis=1), 1., atol=1e-5):
            raise AssertionError("Visual normalization mismatch")
        for frame, digest in zip(metadata["frames"], metadata["image_sha256"]):
            if hashlib.sha256(Path(frame["rgb"]).read_bytes()).hexdigest() != digest:
                raise AssertionError("An encoded RGB source changed")
        features.append({"session": path.parent.name, "frames": len(matrix), "role": metadata["role"],
                         "weights_sha256": metadata["weights_sha256"]})
    encoder_weights_hash = sha256_file(run / "visual_features/encoder_weights.pth")
    if any(row["weights_sha256"] != encoder_weights_hash for row in features):
        raise AssertionError("Preserved visual weights differ from the actual feature runs")
    return {"schema": "cmnav.two_track_audit.v1", "status": "passed", "split_checks": split_checks,
            "execution_traces_checked": trace_count, "feedback_traces_checked": feedback_count,
            "visual_sources": features,
            "scope": "actual executed directed paths, success and distance summaries, disjoint cohorts, certified identity contraction and RGB feature lineage;not_all_internal_imagined_candidates"}, census


def audit_visual_associations(run):
    run = Path(run)
    summary = json.loads((run / "visual_association/summary.json").read_text())
    records = []
    for path in sorted((run / "visual_features").glob("*/features.json")):
        session = path.parent.name
        metadata = json.loads(path.read_text())
        pose_by_id = {}
        for frame in metadata["frames"]:
            trajectory = frame["trajectory_id"]
            if trajectory not in pose_by_id:
                audit_path = Path(frame["rgb"]).parents[3] / "audit" / (trajectory + ".jsonl")
                pose_by_id[trajectory] = {row["observation_index"]: row for row in
                                         (json.loads(line) for line in audit_path.read_text().splitlines())}
        positions = np.asarray([pose_by_id[frame["trajectory_id"]][frame["step"]]["position"] for frame in metadata["frames"]])
        rotations = np.asarray([pose_by_id[frame["trajectory_id"]][frame["step"]]["rotation_xyzw"] for frame in metadata["frames"]])
        rotations /= np.linalg.norm(rotations, axis=1, keepdims=True)
        arrays = np.load(run / "visual_association" / session / "association_scores.npz")
        pairs = arrays["pairs"]
        difference = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
        angles = np.degrees(2 * np.arccos(np.clip(np.abs(np.sum(rotations[pairs[:, 0]] * rotations[pairs[:, 1]], axis=1)), 0, 1)))
        truth = (difference <= .2) & (angles <= 30.0001)
        exact = (difference <= 1e-5) & (angles <= .001)
        duplicate = np.asarray([metadata["image_sha256"][first] == metadata["image_sha256"][second]
                                for first, second in pairs])
        categories = {
            "identical_RGB_exact_pose": duplicate & exact,
            "identical_RGB_nonexact_pose": duplicate & ~exact,
            "different_RGB_exact_pose": ~duplicate & exact,
            "different_RGB_near_pose_proxy": ~duplicate & truth & ~exact,
            "different_RGB_same_place_other_heading": ~duplicate & (difference <= .2) & ~truth,
            "different_RGB_other_place": ~duplicate & (difference > .2),
        }
        if not np.all(np.sum(list(categories.values()), axis=0) == 1):
            raise AssertionError("Visual pair categories do not partition the candidates")
        actual_edges = set()
        by_observation = {(frame["trajectory_id"], frame["step"]): index for index, frame in enumerate(metadata["frames"])}
        for identity, source in by_observation.items():
            successor = (identity[0], identity[1] + 1)
            if successor in by_observation:
                actual_edges.add((source, by_observation[successor]))
        for block in (row for row in summary["blocks"] if row["session"] == session):
            method, metrics = block["method"], block["association"]
            selected = arrays[method] >= metrics["threshold"]
            correct = int(np.count_nonzero(selected & truth))
            if int(selected.sum()) != metrics["selected"] or correct != metrics["true_positive"]:
                raise AssertionError("Visual association counts disagree with independently read poses")
            admitted = {tuple(pair): bool(valid) for pair, valid in zip(pairs[selected], exact[selected])}
            admitted.update({(target, source): valid for (source, target), valid in list(admitted.items())})
            routes = json.loads((run / "visual_association" / session / (method + "_routes.json")).read_text())
            found, strict = 0, 0
            for row in routes["queries"]:
                nodes = row["nodes"]
                if nodes[0] != row["start"]:
                    raise AssertionError("Visual route starts from the wrong observation")
                if row["route_found"]:
                    if nodes[-1] != row["goal"]:
                        raise AssertionError("Visual route claims arrival at the wrong observation")
                    cost, supported = 0, True
                    for edge in zip(nodes, nodes[1:]):
                        if edge in actual_edges:
                            cost += 1
                        elif edge in admitted:
                            supported &= admitted[edge]
                        else:
                            raise AssertionError("Visual route uses an unrecorded action or unselected identity link")
                    if cost != row["action_cost"] or supported != row["all_links_exact_pose"]:
                        raise AssertionError("Visual route costs or identity support disagree with source data")
                    found += 1
                    strict += supported
            if found != routes["routes_found"] or strict != routes["routes_with_only_exact_pose_links"]:
                raise AssertionError("Visual composition summary mismatch")
            if found != block["composition"]["routes_found"] or strict != block["composition"]["routes_with_only_exact_pose_links"]:
                raise AssertionError("Visual aggregate differs from its route artifact")
            records.append({"session": session, "method": method, "pairs_checked": len(pairs),
                            "selected": int(selected.sum()), "tasks_checked": len(routes["queries"]),
                            "routes_found": found, "strictly_supported_routes": int(strict),
                            "pair_categories": {name: {"candidates": int(mask.sum()),
                                "selected": int(np.count_nonzero(mask & selected))}
                                for name, mask in categories.items()}})
    return {"status": "passed", "blocks": records,
            "scope": "independent pose loading, threshold decisions, actual temporal edges and selected identity hypotheses;no_new_physical_execution"}


def audit_training_confirmation(run):
    import torch
    run = Path(run).resolve()
    protocol = json.loads((run / "training_continuation/protocol.json").read_text())
    arm_names = {"balanced_bfs", "spectral_connected", "learned_partition_from_initial", "adaptive_proposal", "flat_d1000", "flat_d2000"}
    graphs, distances, cohorts = {}, {}, {}
    for graph_index in range(len(protocol["graphs"])):
        graph_name = f"graph_{graph_index:03d}"
        graphs[graph_index] = json.loads((run / "adaptive_main" / graph_name / "graph.json").read_text())
        graph = graphs[graph_index]
        distances[graph_index] = independent_distances(graph["n_states"], graph["edges"])
        registered = json.loads((run / "training_continuation" / graph_name / "queries.json").read_text())
        test = {tuple(pair) for pair in registered["splits"]["test"]}
        if test & {tuple(pair) for pair in registered["excluded_pairs"]}:
            raise AssertionError("Continuation query cohort overlaps its registered exclusions")
        development = json.loads((run / "adaptive_main" / graph_name / "queries.json").read_text())["splits"]["development"]
        cohorts[graph_index] = {"development": {tuple(pair) for pair in development}, "test": test}
    census, blocks_checked = [], 0
    for stage in ("training_continuation", "paired_training"):
        summary = json.loads((run / stage / "summary.json").read_text())
        if summary["status"] != "completed":
            raise ValueError("Training confirmation has not finished")
        coverage = set()
        for block in summary["blocks"]:
            graph_index = int(next(part for part in Path(block["bank"]).parts if part.startswith("graph_")).split('_')[-1])
            seed = int(next(part for part in Path(block["bank"]).parts if part.startswith("seed_")).split('_')[-1])
            bank_path = Path(block["bank"])
            case = (graph_index, seed, bank_path.parent.name, bank_path.name, block["method"], block["condition"], block["split"])
            if case in coverage:
                raise AssertionError("Duplicate confirmation evaluation block")
            coverage.add(case)
            path = Path(block["file"])
            if sha256_file(path) != block["sha256"]:
                raise AssertionError("Confirmation execution artifact changed")
            successes, found, statuses = 0, set(), Counter()
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    row = execution_prefix(line)
                    route_check(row, graphs[graph_index]["edges"], distances[graph_index])
                    found.add((row["start"], row["goal"]))
                    successes += row["success"]
                    statuses[row["status"]] += 1
                    census.append({"stage": stage, "graph": graph_index, "bank": block["bank"], "split": block["split"],
                        "method": block["method"], "condition": block["condition"], "start": row["start"], "goal": row["goal"],
                        "success": row["success"], "status": row["status"], "graph_steps": row["graph_steps"],
                        "shortest_steps": row["shortest_steps_audit_only"]})
            expected = cohorts[graph_index]["development" if block["split"] == "development" else "test"]
            if found != expected or sum(statuses.values()) != block["tasks"] or successes != block["successes"]:
                raise AssertionError("Confirmation cohort or result summary is inconsistent")
            blocks_checked += 1
        expected_coverage = set()
        for graph_index in graphs:
            for seed in protocol["seeds"]:
                for arm in arm_names:
                    if stage == "paired_training":
                        expected_coverage.update((graph_index, seed, arm, phase, "cml", condition, "paired_budget_test")
                            for phase in ("before", "after") for condition in ("raw", "calibrated"))
                    else:
                        expected_coverage.update((graph_index, seed, arm, f"extra_{epoch:04d}", "cml", "raw", "development")
                            for epoch in protocol["continuation_epochs"])
                        final_phase = f"extra_{protocol['continuation_epochs'][-1]:04d}"
                        expected_coverage.update((graph_index, seed, arm, final_phase, "cml", condition, "budget_test")
                            for condition in ("raw", "calibrated"))
                        if not arm.startswith("flat_"):
                            expected_coverage.update((graph_index, seed, arm, final_phase, method, "raw", "budget_test")
                                for method in ("dijkstra", "gcml_zero"))
        if coverage != expected_coverage:
            raise AssertionError("Not every registered graph/seed/arm/checkpoint/method was evaluated")
    budgets = []
    structures_checked = 0
    arm_coverage = set()
    for source_path in sorted((run / "training_continuation").glob("graph_*/seed_*/*/source.json")):
        arm = source_path.parent
        arm_coverage.add(str(arm.relative_to(run / "training_continuation")))
        source = json.loads(source_path.read_text())
        for name, digest in source["weights"].items():
            if sha256_file(Path(source["path"]) / name) != digest:
                raise AssertionError("Original training checkpoint was modified")
        consumed = Counter()
        actions = {}
        last_epoch = 0
        expected_epoch_increments = {}
        for epoch in protocol["continuation_epochs"]:
            expected_epoch_increments[f"extra_{epoch:04d}"] = epoch - last_epoch
            last_epoch = epoch
        source_directory = Path(source["path"])
        source_partition = json.loads((source_directory / "partition.json").read_text()) if (source_directory / "partition.json").exists() else None
        source_interface = json.loads((source_directory / "interface.json").read_text()) if (source_directory / "interface.json").exists() else None
        for phase in expected_epoch_increments:
            partition = json.loads((arm / phase / "partition.json").read_text())
            interface = json.loads((arm / phase / "interface.json").read_text())
            if source_partition is not None:
                if partition != source_partition or interface != source_interface:
                    raise AssertionError("Continuation changed a frozen partition or portal interface")
            elif (partition["regions"] != [list(range(interface["n_states"]))] or interface["edges"] or interface["port_nodes"]):
                raise AssertionError("Flat continuation unexpectedly created a hierarchy")
            structures_checked += 1
        seen_reports = set()
        for report_path in sorted(arm.glob("extra_*/*_training.json")):
            report = json.loads(report_path.read_text())
            label = report_path.name.removesuffix("_training.json")
            if report["epochs"] != expected_epoch_increments[report_path.parent.name]:
                raise AssertionError("Continuation checkpoint received a different epoch increment")
            seen_reports.add((report_path.parent.name, label))
            state = torch.load(report_path.with_name(label + ".pt"), map_location="cpu", weights_only=True)
            interface = json.loads((report_path.parent / "interface.json").read_text())
            if label == "high":
                expected_edges, expected_states = interface["edges"], len(interface["port_nodes"])
            else:
                region = interface["regions"][0 if label == "global" else int(label.split('_')[-1])]
                expected_edges, expected_states = region["edges"], len(region["nodes"])
            if state["edges"] != expected_edges or state["n_states"] != expected_states:
                raise AssertionError("A checkpoint changed its state/action vocabulary")
            edge_count, dimension = len(state["edges"]), state["dimension"]
            if report["transitions_per_epoch"] != 4 * edge_count:
                raise AssertionError("Continuation changed the per-edge replay quota")
            if report["updates_added"] != report["epochs"] * report["transitions_per_epoch"]:
                raise AssertionError("Training transition count disagrees with epoch records")
            consumed[label] += report["updates_added"]
            actions[label] = edge_count
            budgets.append({"arm": str(arm), "phase": report_path.parent.name, "model": label,
                "states": state["n_states"], "actions": edge_count, "dimension": dimension,
                "epochs": report["epochs"], "transitions": report["updates_added"],
                "trajectory_batches": report["trajectory_updates_added"], "fit_seconds": report["elapsed_seconds"],
                "dense_readout_training_MACs": 4 * dimension * edge_count * report["updates_added"]})
        if not consumed or any(consumed[label] != source["additional_visits_per_edge"] * edge_count for label, edge_count in actions.items()):
            raise AssertionError("A model did not receive the registered additional training budget")
        final_interface = json.loads((arm / f"extra_{protocol['continuation_epochs'][-1]:04d}/interface.json").read_text())
        expected_models = ({"global"} if arm.name.startswith("flat_") else
            {f"region_{index:03d}" for index, region in enumerate(final_interface["regions"]) if region["edges"]} | {"high"})
        if seen_reports != {(phase, model) for phase in expected_epoch_increments for model in expected_models}:
            raise AssertionError("A regional or high model checkpoint is missing from the budget record")
    expected_arms = {f"graph_{index:03d}/seed_{seed}/{arm}" for index in graphs for seed in protocol["seeds"] for arm in arm_names}
    if arm_coverage != expected_arms:
        raise AssertionError("Some registered training arms have no recoverable records")
    return {"status": "passed", "schema": "cmnav.training_confirmation_audit.v1", "blocks_checked": blocks_checked,
            "execution_records_checked": len(census), "training_reports_checked": len(budgets),
            "frozen_structures_checked": structures_checked,
            "query_counts": {str(index): len(row["test"]) for index, row in cohorts.items()},
            "budget_scope": "equal_additional_visits_per_edge;updates_and_dense_readout_MACs_reported_not_claimed_equal",
            "before_after_device": "CPU"}, census, budgets


def audit_flow_confirmation(run):
    run = Path(run)
    summary = json.loads((run / "flow_confirmation/summary.json").read_text())
    if summary["status"] != "completed":
        raise ValueError("Flow confirmation is incomplete")
    rows = []
    for block in summary["rows"]:
        graph_name = f"graph_{block['graph']:03d}"
        graph = json.loads((run / "adaptive_main" / graph_name / "graph.json").read_text())
        directory = run / "flow_confirmation" / graph_name / f"seed_{block['seed']}"
        results = json.loads((directory / "results.json").read_text())
        flows = np.load(directory / "flows.npz")["flows"]
        expected = {tuple(pair) for pair in json.loads((run / "training_continuation" / graph_name / "queries.json").read_text())["splits"]["test"]}
        if {(row["start"], row["goal"]) for row in results["tasks"]} != expected:
            raise AssertionError("Flow comparison changed the confirmation cohort")
        if not np.isfinite(flows).all() or np.min(flows) < 0:
            raise AssertionError("Stored flows are not finite and nonnegative")
        edges, states = graph["edges"], graph["n_states"]
        for index, task in enumerate(results["tasks"]):
            nodes, actions = task["nodes"], task["actions"]
            if nodes[0] != task["start"] or len(nodes) != len(actions) + 1 or (nodes[-1] == task["goal"]) != task["success"]:
                raise AssertionError("Flow execution endpoints are inconsistent")
            for step, action in enumerate(actions):
                if edges[action] != [nodes[step], nodes[step + 1]] or flows[index, action] <= 1e-6:
                    raise AssertionError("Flow execution left its declared directed positive support")
            outgoing, indegree, divergence = [[] for _ in range(states)], np.zeros(states, dtype=int), np.zeros(states)
            for action, (source, target) in enumerate(edges):
                divergence[source] -= flows[index, action]
                divergence[target] += flows[index, action]
                if flows[index, action] > 1e-6:
                    outgoing[source].append(target)
                    indegree[target] += 1
            demand = np.zeros(states)
            demand[task["start"]], demand[task["goal"]] = -1., 1.
            error = float(np.max(np.abs(divergence - demand)))
            queue, removed = deque(np.flatnonzero(indegree == 0).tolist()), 0
            while queue:
                source = queue.popleft()
                removed += 1
                for target in outgoing[source]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        queue.append(target)
            seen, queue = {task["start"]}, deque([task["start"]])
            while queue:
                source = queue.popleft()
                for target in outgoing[source]:
                    if target not in seen:
                        seen.add(target)
                        queue.append(target)
            other_terminals = [node for node in seen if node != task["goal"] and not outgoing[node]]
            if task["success"] and (error > 1e-5 or removed != states or other_terminals):
                raise AssertionError("A claimed successful flow lacks the registered numerical support certificate")
            rows.append({"graph": block["graph"], "seed": block["seed"], "start": task["start"], "goal": task["goal"],
                         "success": task["success"], "conservation_error": error,
                         "acyclic_support": removed == states, "non_goal_terminals": len(other_terminals)})
    if len(rows) != 192 or sum(row["success"] for row in rows) != sum(block["successes"] for block in summary["rows"]):
        raise AssertionError("Flow cohort counts differ from the registered two-graph two-seed comparison")
    return {"status": "passed", "queries_checked": len(rows), "unique_graph_endpoint_queries": len({(row["graph"], row["start"], row["goal"]) for row in rows}),
            "successes": sum(row["success"] for row in rows), "maximum_conservation_error": max(row["conservation_error"] for row in rows),
            "scope": "saved_numerical_flows_and_actual_directed_routes;not_a_formal_finite_precision_theorem", "rows": rows}


def main(argv=None):
    import argparse
    import csv
    from cmnav.runtime.artifacts import atomic_write_json
    from cmnav.runtime.source_snapshot import archive_package_sources
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-only", action="store_true")
    parser.add_argument("--training-confirmation", action="store_true")
    parser.add_argument("--flow-only", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    budgets = []
    if args.flow_only:
        audit, census = audit_flow_confirmation(args.run), []
    elif args.training_confirmation:
        audit, census, budgets = audit_training_confirmation(args.run)
    elif args.visual_only:
        audit, census = audit_visual_associations(args.run), []
    else:
        audit, census = audit_two_track(args.run)
        audit["visual_association_audit"] = audit_visual_associations(args.run)
    atomic_write_json(args.output / "audit.json", audit)
    if census:
        with (args.output / "task_census.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(census[0]))
            writer.writeheader()
            writer.writerows(census)
    if budgets:
        with (args.output / "training_budget.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(budgets[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(budgets)
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0
