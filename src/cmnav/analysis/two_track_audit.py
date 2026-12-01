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
                            "routes_found": found, "strictly_supported_routes": int(strict)})
    return {"status": "passed", "blocks": records,
            "scope": "independent pose loading, threshold decisions, actual temporal edges and selected identity hypotheses;no_new_physical_execution"}


def main(argv=None):
    import argparse
    import csv
    from cmnav.runtime.artifacts import atomic_write_json
    from cmnav.runtime.source_snapshot import archive_package_sources
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--visual-only", action="store_true")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    if args.visual_only:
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
    print(json.dumps(audit, ensure_ascii=False), flush=True)
    return 0
