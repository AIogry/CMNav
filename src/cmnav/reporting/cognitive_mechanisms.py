"""Audit saved mechanism studies and report paired outcomes without rerunning them."""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import uuid

import numpy as np

from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def _completed(path: Path) -> dict:
    value = json.loads((path / "manifest.json").read_text())
    if value.get("status") != "completed":
        raise ValueError(f"Run is not completed: {path}")
    return value


def _count(pairs: dict, key, success: int, total: int) -> None:
    pairs[key][0] += success
    pairs[key][1] += total


def _paired_counts(counter, task, baseline):
    counter["tasks"] += 1
    counter["successes"] += int(task["success"])
    counter["baseline_successes"] += int(baseline["success"])
    counter["wins"] += int(task["success"] and not baseline["success"])
    counter["losses"] += int(baseline["success"] and not task["success"])
    if task["success"] and baseline["success"]:
        counter["joint_successes"] += 1
        counter["model_transitions"] += task["model_transitions"]
        counter["baseline_transitions"] += baseline["model_transitions"]
        counter["path_steps"] += task["graph_steps"]
        counter["baseline_path_steps"] += baseline["graph_steps"]
    if not task["success"]:
        counter["failure_" + str(task["reason"])] += 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ideal", type=Path, required=True)
    parser.add_argument("--trained", type=Path, required=True)
    parser.add_argument("--hierarchy", type=Path)
    parser.add_argument("--observed", type=Path)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--census", type=Path)
    parser.add_argument("--gate-counterfactual", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    ideal, trained = _completed(args.ideal), _completed(args.trained)
    hierarchy = _completed(args.hierarchy) if args.hierarchy else None
    output = args.output or Path("outputs/cognitive_mechanisms_reports") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    for run in (args.ideal, args.trained, args.hierarchy, args.observed, args.search, args.census, args.gate_counterfactual):
        if run is not None:
            for filename in ("manifest.json", "protocol.json"):
                path = run / filename
                inputs[str(path.resolve())] = sha256_file(path)
    archive_package_sources(output / "source")
    ideal_totals = defaultdict(lambda: [0, 0])
    closed_totals = defaultdict(lambda: [0, 0])
    native_totals = defaultdict(lambda: [0, 0])
    native_by_topology = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    closed_by_topology = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    hierarchy_totals = defaultdict(lambda: [0, 0])
    paired_changes = defaultdict(lambda: Counter())
    strong_search_comparisons = defaultdict(lambda: Counter())
    hierarchy_strata = defaultdict(Counter)
    phase_work = defaultdict(lambda: Counter())
    primary_baseline = "flat_gcml"
    checked_tasks = Counter()
    ideal_protocol = json.loads((args.ideal / "protocol.json").read_text())
    trained_protocol = json.loads((args.trained / "protocol.json").read_text())
    if len(ideal["conditions"]) != len(ideal_protocol["graphs"]) * len(ideal_protocol["encodings"]):
        raise ValueError("Ideal condition count differs from protocol")
    if len(trained["conditions"]) != len(trained_protocol["graphs"]) * len(trained_protocol["dimensions"]) * len(trained_protocol["seeds"]):
        raise ValueError("Trained condition count differs from protocol")
    for condition in ideal["conditions"]:
        directory = Path(condition["result_directory"])
        graph_path = directory.parent / "graph.json"
        graph = json.loads(graph_path.read_text())
        inputs[str(graph_path.resolve())] = sha256_file(graph_path)
        edges = graph["edges"]
        for reference in ("current", "initial"):
            path = directory / f"{reference}.json"
            document = json.loads(path.read_text())
            successes = 0
            identities = set()
            for task in document["tasks"]:
                identity = task["start"], task["goal"]
                if identity in identities or identity[0] == identity[1]:
                    raise ValueError("Duplicate or identity task in ideal all-pairs cohort")
                identities.add(identity)
                audit = audit_graph_actions(task["actions"], *identity, edges, [1.] * len(edges))
                if audit["graph_arrived"] != task["success"] or not audit["continuous_valid"]:
                    raise ValueError("Ideal stored trajectory does not reproduce its result")
                successes += int(task["success"])
            if successes != condition["methods"][reference]["successes"] or len(identities) != condition["methods"][reference]["reachable_nonidentity_pairs"]:
                raise ValueError("Ideal counts disagree with raw task records")
            inputs[str(path.resolve())] = sha256_file(path)
            checked_tasks["ideal"] += len(identities)
            if condition["bidirected"]:
                _count(ideal_totals, (condition["encoding"], reference), successes, len(identities))
    for condition in trained["conditions"]:
        directory = Path(condition["directory"])
        graph_path = directory / "graph.json"
        graph = json.loads(graph_path.read_text())
        inputs[str(graph_path.resolve())] = sha256_file(graph_path)
        edges = graph["edges"]
        edge_pairs = set(map(tuple, edges))
        topology = "bidirected" if all((t, s) in edge_pairs for s, t in edge_pairs) else "directed"
        if condition["geometry"]["consumed_transitions"] != len(edges) * trained_protocol["visits_per_edge"] * trained_protocol["epochs"]:
            raise ValueError("Low training transition accounting disagrees with frozen schedule")
        for name, summary in condition["closed_loop"].items():
            path = directory / f"{name}.json"
            data = json.loads(path.read_text())
            for task in data["tasks"]:
                audit = audit_graph_actions(task["actions"], task["start"], task["goal"], edges, [1.] * len(edges))
                if not audit["continuous_valid"] or audit["graph_arrived"] != task["success"]:
                    raise ValueError("Closed-loop trajectory disagrees with stored success")
            successes = sum(t["success"] for t in data["tasks"])
            if successes != summary["successes"] or len(data["tasks"]) != summary["reachable_nonidentity_pairs"]:
                raise ValueError("Closed-loop raw counts disagree")
            _count(closed_totals, name, successes, len(data["tasks"]))
            _count(closed_by_topology[topology], name, successes, len(data["tasks"]))
            inputs[str(path.resolve())] = sha256_file(path)
            checked_tasks["trained_closed_loop"] += len(data["tasks"])
        for row in condition["native_gcml"]:
            path = directory / (row["condition"]["name"] + ".jsonl.gz")
            successes, count = 0, 0
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    task, plan = record["task"], record["planning"]
                    selected = plan["selected_candidate_id"]
                    candidate = next((c for c in plan["candidates"] if c["id"] == selected), None)
                    success = candidate is not None and audit_graph_actions(candidate["actions"], task["start"], task["goal"],
                                                                           edges, [1.] * len(edges))["graph_arrived"]
                    if success != task["success"]:
                        raise ValueError("Native GCML selected route failed independent report audit")
                    successes += int(success)
                    count += 1
            if successes != row["counts"]["successes"] or count != row["tasks"]:
                raise ValueError("Native GCML counts disagree with raw candidates")
            _count(native_totals, row["condition"]["name"], successes, count)
            _count(native_by_topology[topology], row["condition"]["name"], successes, count)
            inputs[str(path.resolve())] = sha256_file(path)
            checked_tasks["native_gcml"] += count
    hierarchy_rows = []
    hierarchy_recoveries = []
    if hierarchy is not None:
        hierarchy_protocol = json.loads((args.hierarchy / "protocol.json").read_text())
        primary_baseline = hierarchy_protocol.get("comparison_baseline", "flat_gcml")
        expected = sum(c["seed"] in hierarchy_protocol["seeds"] for c in trained["conditions"]) * len(hierarchy_protocol["landmark_spans"]) * len(hierarchy_protocol["conditions"])
        if len(hierarchy["conditions"]) != expected:
            raise ValueError("Hierarchy condition count differs from protocol")
        identities = [(r["graph_index"], r["dimension"], r["seed"], r["span"], r["condition"]["name"])
                      for r in hierarchy["conditions"]]
        if len(identities) != len(set(identities)):
            raise ValueError("Repeated hierarchy condition identity")
        for path, digest in hierarchy.get("reused_input_hashes", {}).items():
            if sha256_file(Path(path)) != digest:
                raise ValueError("A reused high-level model/structure/training input changed")
            inputs[str(Path(path).resolve())] = digest
        for row in hierarchy["conditions"]:
            parent_candidates = [c for c in trained["conditions"]
                                 if c["graph_index"] == row["graph_index"] and c["seed"] == row["seed"]
                                 and sha256_file(Path(c["directory"]) / "model.pt") == row["source_model_sha256"]]
            if len(parent_candidates) != 1:
                raise ValueError("Hierarchy source checkpoint cannot be uniquely verified")
            source_directory = Path(parent_candidates[0]["directory"])
            if sha256_file(source_directory / "walks.json") != row["source_walks_sha256"]:
                raise ValueError("Hierarchy source replay fingerprint changed")
            low_graph = json.loads((source_directory / "graph.json").read_text())
            low_edges = low_graph["edges"]
            edge_set = set(map(tuple, low_edges))
            topology = "bidirected" if all((t, s) in edge_set for s, t in edge_set) else "directed"
            baseline = {(t["start"], t["goal"]): t for t in row["methods"][primary_baseline]["task_results"]}
            search_baseline = {(t["start"], t["goal"]): t for t in row["methods"].get("flat_model_search", {}).get("task_results", [])}
            for method, values in row["methods"].items():
                if len({(t["start"], t["goal"]) for t in values["task_results"]}) != values["tasks"]:
                    raise ValueError("Duplicate hierarchy task identity")
                if {(t["start"], t["goal"]) for t in values["task_results"]} != set(baseline):
                    raise ValueError("Hierarchy method cohorts are not paired")
                key = row["condition"]["name"], row["span"], method
                _count(hierarchy_totals, key, values["counts"]["successes"], values["tasks"])
                source = Path(row["directory"]) / f"{row['condition']['name']}_{method}.jsonl.gz"
                successes, count = 0, 0
                expected_tasks = {(t["start"], t["goal"]): t for t in values["task_results"]}
                raw_seen = set()
                with gzip.open(source, "rt", encoding="utf-8") as stream:
                    for line in stream:
                        task = json.loads(line)
                        identity = task["start"], task["goal"]
                        if identity in raw_seen or identity not in expected_tasks:
                            raise ValueError("Raw hierarchy cohort has repeated or unexpected queries")
                        raw_seen.add(identity)
                        if any(task.get(k) != v for k, v in expected_tasks[identity].items()):
                            raise ValueError("Hierarchy per-task manifest differs from raw execution")
                        if len(task["nodes"]) - 1 != task["graph_steps"] or len(task["trace"]) != task["graph_steps"]:
                            raise ValueError("Hierarchy route length accounting failed")
                        node = task["start"]
                        for step in task["trace"]:
                            if step["source"] != node:
                                raise ValueError("Discontinuous hierarchy execution")
                            node = step["target"]
                        if task["success"] != (node == task["goal"]):
                            raise ValueError("Hierarchy arrival disagrees with actual trace")
                        audit = audit_graph_actions([step["action"] for step in task["trace"]],
                                                    task["start"], task["goal"], low_edges, [1.] * len(low_edges))
                        if not audit["continuous_valid"] or audit["graph_arrived"] != task["success"] or audit["valid_prefix_nodes"] != task["nodes"]:
                            raise ValueError("Hierarchy execution does not match original observed graph actions")
                        if sum(query.get("model_transitions", 0) for query in task["queries"]) != task["model_transitions"]:
                            raise ValueError("Hierarchy model-transition accounting disagrees with queries")
                        for query in task["queries"]:
                            phase_work[key][query["phase"]] += query.get("model_transitions", 0)
                            diagnostic = query.get("diagnostics")
                            if diagnostic is None:
                                continue
                            if query["kind"] == "learned_model_search":
                                recomputed = sum(len(step["candidates"]) for step in diagnostic["trace"])
                                if len(diagnostic["trace"]) != diagnostic["expanded_states"]:
                                    raise ValueError("Learned-search expansion count disagrees with trace")
                            else:
                                recomputed = sum(len(candidate["actions"]) for candidate in diagnostic["candidates"])
                            if recomputed != query["model_transitions"]:
                                raise ValueError("Query work count disagrees with actual prediction records")
                        if task["model_transitions"] > task["config"]["max_model_transitions"]:
                            raise ValueError("Hierarchy exceeded its declared model budget")
                        if task.get("recovery") is not None:
                            recovery = task["recovery"]
                            query = task["queries"][recovery["query_id"]]
                            if (query["phase"] != "fallback_goal" or query["start"] != recovery["start"]
                                    or query["model_transitions_before"] != recovery["model_transitions_before"]
                                    or recovery["remaining_model_transitions"] != task["config"]["max_model_transitions"] - recovery["model_transitions_before"]):
                                raise ValueError("Fallback reset its state or prediction budget")
                            hierarchy_recoveries.append({"graph": row["graph_index"], "seed": row["seed"],
                                "span": row["span"], "condition": row["condition"]["name"], "method": method,
                                "start": task["start"], "goal": task["goal"], "success": task["success"],
                                "model_transitions": task["model_transitions"], "recovery": recovery,
                                "fallback_model_transitions": query["model_transitions"]})
                        successes += int(task["success"])
                        count += 1
                if successes != values["counts"]["successes"] or count != values["tasks"]:
                    raise ValueError("Hierarchy counts disagree with raw task records")
                checked_tasks["hierarchy"] += count
                inputs[str(source.resolve())] = sha256_file(source)
                for task in values["task_results"]:
                    base = baseline[(task["start"], task["goal"])]
                    paired_changes[key]["wins"] += int(task["success"] and not base["success"])
                    paired_changes[key]["losses"] += int(base["success"] and not task["success"])
                    if search_baseline:
                        strong = search_baseline[(task["start"], task["goal"])]
                        counter = strong_search_comparisons[key]
                        _paired_counts(counter, task, strong)
                        stratum = (*key, low_graph["family"], topology, row["n_states"])
                        _paired_counts(hierarchy_strata[stratum], task, strong)
                hierarchy_rows.append({"graph": row["graph_index"], "seed": row["seed"], "span": row["span"],
                                       "condition": row["condition"]["name"], "method": method,
                                       "family": low_graph["family"], "topology": topology, "n_states": row["n_states"],
                                       "successes": successes, "tasks": count,
                                       "model_transitions": values["counts"]["model_transitions"],
                                       "elapsed_seconds": values["elapsed_seconds"],
                                       "graph_expansions": values["counts"].get("graph_expansions", 0),
                                       "structure": row["structure"],
                                       "mean_success_stretch": float(np.mean([t["path_stretch"] for t in values["task_results"] if t["success"]])) if successes else None})
    summary = {"checked_tasks": dict(checked_tasks), "ideal": {"/".join(k): v for k, v in ideal_totals.items()},
               "closed_loop": dict(closed_totals), "native_gcml": dict(native_totals),
               "native_by_topology": {k: dict(v) for k, v in native_by_topology.items()},
               "closed_by_topology": {k: dict(v) for k, v in closed_by_topology.items()},
               "hierarchy": {"/".join(map(str, k)): v for k, v in hierarchy_totals.items()},
               "paired_hierarchy_changes": {"/".join(map(str, k)): dict(v) for k, v in paired_changes.items()},
               "hierarchy_primary_baseline": primary_baseline,
               "strong_search_comparisons": {"/".join(map(str, k)): dict(v) for k, v in strong_search_comparisons.items()},
               "hierarchy_strata": [{"condition": k[0], "span": k[1], "method": k[2], "family": k[3],
                                      "topology": k[4], "n_states": k[5], **dict(v)} for k, v in hierarchy_strata.items()],
               "phase_model_transitions": {"/".join(map(str, k)): dict(v) for k, v in phase_work.items()},
               "hierarchy_recoveries": hierarchy_recoveries,
               "hierarchy_rows": hierarchy_rows}
    for key, run in (("observed", args.observed), ("search", args.search), ("gate_counterfactual", args.gate_counterfactual)):
        if run is not None:
            summary[key] = _audit_observed_run(run, inputs)
            checked_tasks[key] += summary[key]["checked_records"]
    if args.census:
        summary["census"] = _audit_census(args.census, inputs)
    summary["checked_tasks"] = dict(checked_tasks)
    atomic_write_json(output / "summary.json", summary)
    if summary["hierarchy_strata"]:
        columns = ["condition", "span", "method", "family", "topology", "n_states", "tasks", "successes",
                   "baseline_successes", "joint_successes", "wins", "losses", "model_transitions",
                   "baseline_transitions", "path_steps", "baseline_path_steps"]
        with (output / "hierarchy_strata.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({k: row.get(k, 0) for k in columns} for row in summary["hierarchy_strata"])
    atomic_write_json(output / "input_hashes.json", inputs)
    _figures(output, ideal, summary)
    _report(output, args, summary)
    # Detect changes to any input read for this report.
    if any(sha256_file(Path(path)) != digest for path, digest in inputs.items()):
        raise RuntimeError("Input changed during report generation")
    atomic_write_json(output / "verification.json", {"status": "passed", "checks": dict(checked_tasks),
                      "raw_routes_reaudited": True, "condition_counts_checked": True,
                      "input_hashes_rechecked": True,
                      "limitation": "Checks saved execution and counts; does not independently reproduce training or certify novelty."})
    print(f"Mechanism report: {(output / 'report.md').resolve()}")
    return 0


def _audit_census(run: Path, inputs: dict) -> dict:
    manifest = _completed(run)
    graph_path = Path(manifest["inputs"]["graph"])
    graph = json.loads(graph_path.read_text())
    edges = graph["edges"]
    n_states = len(graph["positions"])
    results = []
    for entry in manifest["conditions"]:
        path = run / (entry["condition"]["name"] + ".json")
        audit = json.loads(path.read_text())
        count = Counter()
        if {r["state"] for r in audit["states_detail"]} != set(range(n_states)) or len(audit["states_detail"]) != n_states:
            raise ValueError("Census does not cover every state exactly once")
        for row in audit["states_detail"]:
            expected = {a for a, pair in enumerate(edges) if pair[0] == row["state"]}
            predicted = set(row["predicted_actions"])
            if expected != set(row["expected_actions"]):
                raise ValueError("Census labels disagree with source graph")
            count["gate_false_positive"] += len(predicted - expected)
            count["gate_false_negative"] += len(expected - predicted)
            count["exact_gate_states"] += int(predicted == expected)
            if {r["action"] for r in row["observed_transitions"]} != expected:
                raise ValueError("Census omitted observed transitions")
            for transition in row["observed_transitions"]:
                target = edges[transition["action"]][1]
                if transition["true_target"] != target:
                    raise ValueError("Census successor label disagrees")
                count["observed_actions_checked"] += 1
                count["runtime_correct_targets"] += int(transition["runtime"]["associated"] and transition["runtime"]["node"] == target)
        if any(audit["counts"][key] != value for key, value in count.items()):
            raise ValueError("Census counts disagree with per-state records")
        results.append({"condition": entry["condition"], "counts": dict(count),
                        "matches": entry["matches"], "max_prediction_error": audit["maximum_prediction_error_l2"],
                        "min_state_separation": audit["minimum_state_separation_float64"]})
        inputs[str(path.resolve())] = sha256_file(path)
    for key, path in manifest["inputs"].items():
        if sha256_file(Path(path)) != manifest["input_hashes"][key]:
            raise ValueError("Census source fingerprint changed")
        inputs[path] = manifest["input_hashes"][key]
    return {"directory": str(run.resolve()), "states": n_states, "actions": len(edges), "conditions": results}


def _audit_observed_run(run: Path, inputs: dict) -> dict:
    manifest = _completed(run)
    graph_path, tasks_path = run / "graph.json", run / "tasks.json"
    graph, tasks = json.loads(graph_path.read_text()), json.loads(tasks_path.read_text())
    edges = graph["edges"]
    historical = set(map(tuple, tasks["historical"]))
    selected = historical | set(map(tuple, tasks["new_stratified"]))
    for path in (graph_path, tasks_path):
        inputs[str(path.resolve())] = sha256_file(path)
    rows, checked = {}, 0
    for group in ("native_gcml", "learned_model_search"):
        for condition in manifest.get(group, []):
            name = condition["condition"]["name"]
            path = run / (name + ".jsonl.gz")
            count = Counter()
            identities = set()
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                for line in stream:
                    record = json.loads(line)
                    task, plan = record["task"], record["planning"]
                    pair = task["start"], task["goal"]
                    if pair in identities or pair not in selected:
                        raise ValueError("Observed-graph task cohort changed or repeats")
                    identities.add(pair)
                    if group == "native_gcml":
                        candidate = next((c for c in plan["candidates"] if c["id"] == plan["selected_candidate_id"]), None)
                        actions = candidate["actions"] if candidate is not None else None
                    else:
                        actions = plan["actions"]
                        if plan["information"]["goal_distances_used"] or plan["information"]["observed_edge_targets_used"]:
                            raise ValueError("Learned search changed its declared information boundary")
                        if plan["model_transitions"] > plan["transition_budget"]:
                            raise ValueError("Learned search exceeded its budget")
                    audit = audit_graph_actions(actions or [], *pair, edges, [1.] * len(edges))
                    success = actions is not None and audit["graph_arrived"]
                    if success != task["success"]:
                        raise ValueError("Observed-graph selected action route failed re-audit")
                    cohort = "historical" if pair in historical else "new"
                    count[cohort + "_success"] += int(success)
                    count[cohort + "_tasks"] += 1
                    count["successes"] += int(success)
                    count["tasks"] += 1
                    count["model_transitions"] += plan["model_transitions"]
                    count["expanded_states"] += plan.get("expanded_states", 0)
                    count["successful_route_steps"] += len(actions) if success else 0
            if identities != selected or count["successes"] != condition["counts"]["successes"]:
                raise ValueError("Observed-graph condition counts disagree")
            inputs[str(path.resolve())] = sha256_file(path)
            rows[name] = {"group": group, "condition": condition["condition"],
                          "gate_repair": condition.get("gate_repair"), **dict(count)}
            checked += len(identities)
    for name, expected in manifest.get("closed_loop", {}).items():
        path = run / (name + ".json")
        record = json.loads(path.read_text())
        success = 0
        identities = set()
        for task in record["tasks"]:
            pair = task["start"], task["goal"]
            if pair in identities:
                raise ValueError("Repeated observed closed-loop task")
            identities.add(pair)
            audit = audit_graph_actions(task["actions"], *pair, edges, [1.] * len(edges))
            if audit["graph_arrived"] != task["success"]:
                raise ValueError("Observed closed-loop success disagrees")
            success += int(task["success"])
        if identities != selected or success != expected["successes"]:
            raise ValueError("Observed closed-loop cohort or counts disagree")
        inputs[str(path.resolve())] = sha256_file(path)
        checked += len(identities)
    for key, digest in manifest["input_hashes"].items():
        path = Path(manifest["inputs"][key])
        if sha256_file(path) != digest:
            raise ValueError("Observed source input has changed")
        inputs[str(path)] = digest
    from cmnav.memory.graph_search import shortest_path
    classical = []
    for start, goal in sorted(selected):
        actions, expansions = shortest_path(graph["n_states"], edges, [1.] * len(edges), start, goal)
        if actions is None or not audit_graph_actions(actions, start, goal, edges, [1.] * len(edges))["graph_arrived"]:
            raise ValueError("The classical reference failed on a declared reachable query")
        classical.append({"start": start, "goal": goal, "steps": len(actions), "expansions": expansions})
    return {"directory": str(run.resolve()), "bidirected": manifest["bidirected"], "states": graph["n_states"],
            "actions": len(edges), "rows": rows, "closed_loop": manifest["closed_loop"],
            "checked_records": checked, "dijkstra_reference": classical,
            "cohort_sizes": {"historical": len(historical), "new": len(selected - historical)}}


def _figures(output: Path, ideal: dict, summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7), constrained_layout=True)
    selected = [c for c in ideal["conditions"] if c["encoding"] == "identity" and c["graph_index"] in (0, 1, 2, 4, 9, 10)]
    x = np.arange(len(selected))
    for offset, reference, color, label in ((-.18, "current", "#cf5f52", "Re-query"), (.18, "initial", "#277a91", "Fixed reference")):
        axes[0].bar(x + offset, [100 * c["methods"][reference]["success_rate"] for c in selected], .36, label=label, color=color)
    axes[0].set_xticks(x, [f"{c['family'].replace('parallel_routes', 'Parallel')}\nn={c['states']}" for c in selected], rotation=30, ha="right")
    axes[0].set_ylim(0, 125)
    axes[0].set_ylabel("Successful ordered pairs (%)")
    axes[0].set_title("Exact inverse / exact state and gate")
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", ncol=2)
    preferred = ["raw_current", "G_current", "WG_current", "G_initial", "WVG_current", "raw_initial", "WVG_initial"]
    names = [name for name in preferred if name in summary["native_gcml"]]
    labels = {"raw_current": "Raw", "G_current": "+G", "WG_current": "+WG", "WVG_current": "+WVG",
              "raw_initial": "Raw\nfixed", "G_initial": "+G\nfixed", "WVG_initial": "+WVG\nfixed"}
    values = [summary["native_gcml"][name] for name in names]
    axes[1].bar(range(len(names)), [100 * s / n for s, n in values], color=["#277a91" if name.endswith("initial") else "#cf5f52" for name in names])
    axes[1].set_xticks(range(len(names)), [labels[name] for name in names], rotation=30, ha="right")
    for i, (success, total) in enumerate(values):
        axes[1].text(i, 100 * success / total + 2, f"{success}/{total}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 113)
    axes[1].set_title("Native GCML: frozen trained maps")
    axes[1].set_ylabel("Successful query-seed records (%)")
    names = ["raw_current", "raw_initial", "minimum_norm_current", "minimum_norm_initial"]
    values = [summary["closed_loop"][name] for name in names]
    axes[2].bar(range(4), [100 * s / n for s, n in values], color=["#cf5f52", "#277a91", "#cf5f52", "#277a91"])
    axes[2].set_xticks(range(4), ["Raw W\nre-query", "Raw W\nfixed", "Fitted W\nre-query", "Fitted W\nfixed"], rotation=25, ha="right")
    axes[2].set_ylim(0, 113)
    axes[2].set_title("Trained Q / exact current observations")
    axes[2].set_ylabel("Successful pair-seed records (%)")
    for i, (success, total) in enumerate(values):
        axes[2].text(i, 100 * success / total + 2, f"{success}/{total}", ha="center", fontsize=8)
    fig.savefig(output / "inverse_mechanisms.png", dpi=180)
    fig.savefig(output / "inverse_mechanisms.svg")
    plt.close(fig)
    if summary["hierarchy_rows"]:
        available = list(dict.fromkeys(key.split("/")[0] for key in summary["hierarchy"]))
        height = (len(available) + 1) // 2
        fig, axes = plt.subplots(height, 2, figsize=(12, 4 * height), constrained_layout=True, squeeze=False)
        methods = {"flat_gcml": ("Flat", "#7a7d84"), "hierarchical_dijkstra": ("High Dijkstra", "#d39532"),
                   "hierarchical_gcml": ("High GCML", "#277a91"),
                   "flat_model_search": ("Flat model BFS", "#327c42"),
                   "hierarchical_model_search": ("Hierarchical model BFS", "#7c4ca5"),
                   "hierarchical_dijkstra_model_search": ("High Dijkstra + model BFS", "#ae6878")}
        titles = {"G_current": "Calibrated G / re-query", "WVG_current": "Calibrated W,V,G / re-query",
                  "WVG_initial": "Calibrated W,V,G / fixed reference", "G_current_noise": "Calibrated G / re-query + noise",
                  "raw_current": "Raw parameters / re-query", "G_current_budget4": "Calibrated G / budget 4n"}
        for ax, condition in zip(axes.flat, available + [None] * (height * 2 - len(available))):
            if condition is None:
                ax.set_visible(False)
                continue
            for method, (label, color) in methods.items():
                points = sorted((int(key.split("/")[1]), 100 * value[0] / value[1])
                                for key, value in summary["hierarchy"].items()
                                if key.startswith(condition + "/") and key.endswith("/" + method))
                if points:
                    ax.plot([p[0] for p in points], [p[1] for p in points], "o-", label=label, color=color)
            ax.set_title(titles.get(condition, condition.replace("_", " ")))
            ax.set_xlabel("Landmark selection interval")
            ax.set_ylabel("Successful paired records (%)")
            ax.set_ylim(0, 105)
            ax.legend(frameon=False, fontsize=8)
        fig.savefig(output / "hierarchy_scales.png", dpi=180)
        fig.savefig(output / "hierarchy_scales.svg")
        plt.close(fig)


def _report(output: Path, args, summary: dict) -> None:
    lines = ["# CML/GCML 机制分析与层次化对照", "",
             "本报告重新审计保存的逐任务路线和候选，不重跑训练。所有成绩属于给定有限图或已观察经验图的机制诊断，不是视觉或真机导航。",
             "", "## 输入与范围", "", f"- 理想模型：{args.ideal.resolve()}", f"- 实际训练：{args.trained.resolve()}"]
    if args.hierarchy:
        lines.append(f"- 层次化：{args.hierarchy.resolve()}")
    if args.observed:
        lines.append(f"- 原经验图：{args.observed.resolve()}")
    if args.search:
        lines.append(f"- 模型内系统搜索：{args.search.resolve()}")
    lines += ["", "每个起终点对在不同训练种子或尺度下的结果相关；表中分母是记录数，不是独立环境数量。随机图初次探索未失败，随后构造双 hub 反例；验证协议明确保留该探索历史。",
              "", "## 理想逆模型：失效不是必须由预测误差造成", "",
              "两 hub 各有 k 条长度 L 的分支到共同目标，当 kL>k+L，最小范数逆读出的逐步重查产生严格两点循环。k=3,L=2 只需9个状态。固定最初参考使反向动作得负分，从而避免该反例。",
              "", "| 编码/参考 | 双向图成功记录 |", "| --- | ---: |"]
    lines += [f"| {key} | {value[0]}/{value[1]} |" for key, value in summary["ideal"].items()]
    lines += ["", "固定参考全成功的条件：有限双向连通图、编码在转移差空间上单射、精确最小范数逆、完整合法当前动作、无噪声、足够步数。该条件不保证最短路径。三维有损编码明显不满足保证。",
              "", "## 原生 GCML：同一冻结模型上的交叉消融", "",
              "W 为最小范数逆拟合；V 为准确的已观察状态差；G 为全部已观察节点的可用动作读出拟合。三者都不使用测试最短路径或测试目标标签。它们增加了离线求解/记忆访问条件，不能算原始局部更新的免费能力。",
              "", "| 条件 | 成功记录 |", "| --- | ---: |"]
    lines += [f"| {key} | {value[0]}/{value[1]} |" for key, value in summary["native_gcml"].items()]
    lines += ["", "这批模型的一步预测误差已经很小，G 校准与 W 校准仍影响任务结果。单独固定参考未自动修复所有原始模型；必须区分门控、逆读出、预测和查询语义。当前训练轮数固定，不能由原始模型成绩推断任意训练预算下的能力上限。",
              "", "![逆模型与交叉消融](inverse_mechanisms.png)", "", "## 闭环查询集", "",
              "这里每一步接收真实下一节点并使用真实当前动作集合，不能与完全内部想象混为同一个信息条件。", "",
              "查询集是否为穷举或固定抽样，以源协议及每项pair_selection为准；距离分层样本不是均匀随机任务的无偏成功率估计。", "",
              "| 读出/参考 | 成功记录 |", "| --- | ---: |"]
    lines += [f"| {key} | {value[0]}/{value[1]} |" for key, value in summary["closed_loop"].items()]
    if len(summary["native_by_topology"]) > 1:
        lines += ["", "### 分开双向与有向图", "", "| 图类别 | 原生GCML条件 | 成功记录 |", "| --- | --- | ---: |"]
        for topology, rows in summary["native_by_topology"].items():
            lines += [f"| {topology} | {name} | {v[0]}/{v[1]} |" for name, v in rows.items()]
    if summary["hierarchy"]:
        hprotocol = json.loads((args.hierarchy / "protocol.json").read_text())
        local_candidates = hprotocol["planning"]["candidates"]
        flat_candidates = hprotocol["planning"]["flat_candidates"]
        candidate_note = ("本轮每次查询均为单候选，已排除零噪声重复采样；仍需区分查询次数、每层词表和预处理成本。"
                          if local_candidates == flat_candidates == 1 else
                          f"零噪声下重复候选没有独立采样价值；本轮平坦{flat_candidates}候选与局部{local_candidates}候选的计算量差不能直接作为层次加速证据，必须补单候选和计算预算曲线。")
        lines += ["", "## 现有 landmark 层次方案", "",
                  "复用原有轨迹选点、宏轨迹重放和两层执行代码；高层有额外训练与参数。所有方法共享总模型转移上限，实际消耗及每层词表不同，不称为严格 FLOPs 匹配。固定参考在每次子查询开始时重置。" + candidate_note,
                  "", f"下表胜负基准为 `{summary['hierarchy_primary_baseline']}`。",
                  "", "| 条件/尺度/方法 | 成功记录 | 相对平坦新增成功 | 相对平坦新增失败 |",
                  "| --- | ---: | ---: | ---: |"]
        for key, value in summary["hierarchy"].items():
            paired = summary["paired_hierarchy_changes"][key]
            lines.append(f"| {key} | {value[0]}/{value[1]} | {paired['wins']} | {paired['losses']} |")
        lines += ["", "![尺度对照](hierarchy_scales.png)", "",
                  "不要把不同尺度重复出现的同一平坦结果相加为更多独立证据。每张图、种子、尺度的实际模型转移数、图搜索展开数、成功路线代价和高层额外训练量保存在 summary.json 与源记录。先查看逐图胜负和失败阶段，再判断层次化适用范围。"]
        if summary["strong_search_comparisons"]:
            lines += ["", "### 与强平坦模型搜索配对比较", "",
                      "以下工作量和路径比率只在双方都成功的同一查询上计算。预测数不是FLOPs；比例是配对子集内总数之比。失败次数另列。",
                      "", "| 条件/尺度/方法 | 共同成功 | 胜/负 | 预测数比 | 路径边数比 |", "| --- | ---: | ---: | ---: | ---: |"]
            for key, value in summary["strong_search_comparisons"].items():
                if key.endswith("/flat_model_search"):
                    continue
                work = value["model_transitions"] / value["baseline_transitions"] if value.get("baseline_transitions") else None
                path = value["path_steps"] / value["baseline_path_steps"] if value.get("baseline_path_steps") else None
                lines.append(f"| {key} | {value.get('joint_successes', 0)} | {value['wins']}/{value['losses']} | {work:.3f} | {path:.3f} |" if work is not None and path is not None else
                             f"| {key} | 0 | {value['wins']}/{value['losses']} | — | — |")
            lines += ["", "各阶段预测开销详见summary.json的phase_model_transitions；区分直接尝试、高层查询与局部宏执行，不能将它们都归因为高层表示。"]
            lines += ["", "按图族、有向性、规模、尺度和条件分组的完整配对计数见[hierarchy_strata.csv](hierarchy_strata.csv)。其中预测与路径总量均只含共同成功任务，失败原因保存在summary.json的hierarchy_strata。两个训练种子不等于两个独立拓扑；完整工作量仍须计入高层额外模型和预处理。"]
            if summary["hierarchy_recoveries"]:
                recovery_groups = defaultdict(Counter)
                for row in summary["hierarchy_recoveries"]:
                    counter = recovery_groups[row["condition"], row["span"], row["method"]]
                    counter["attempts"] += 1
                    counter["successes"] += int(row["success"])
                    counter["additional_predictions"] += row["fallback_model_transitions"]
                lines += ["", "### 层次失败后的剩余预算恢复", "",
                          "只在层次尝试失败后调用一次平坦模型搜索；此前失败预测和实际移动均保留。恢复沿用当前真实状态与剩余全局预算，没有重新发放预算，也不执行经验库见证路径。逐任务信息见summary.json的hierarchy_recoveries。",
                          "", "| 条件/尺度/方法 | 恢复尝试 | 恢复成功 | 额外模型预测 |", "| --- | ---: | ---: | ---: |"]
                for key, row in recovery_groups.items():
                    lines.append(f"| {'/'.join(map(str, key))} | {row['attempts']} | {row['successes']} | {row['additional_predictions']} |")
    if "observed" in summary or "search" in summary or "gate_counterfactual" in summary:
        lines += ["", "## 原MP3D经验图与有向边界", "",
                  "以下在同一冻结经验图上检查，并未运行Habitat物理控制。旧5个开发查询与48个新分层抽样查询分开计数；新查询仍属于已观察的同一场景。模型内搜索只用G、V和原型检索生成未来边，真实图仅事后检查；回溯与访问记忆属于明确增加的计算机制，不能称为单次CML查询的能力。",
                  "", "| 条件 | 总成功 | 旧任务 | 新查询 | 模型转移合计 | 搜索展开 | 成功路径平均边数 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for group in ("observed", "search", "gate_counterfactual"):
            if group not in summary:
                continue
            for name, value in summary[group]["rows"].items():
                steps = f"{value['successful_route_steps'] / value['successes']:.2f}" if value["successes"] else "—"
                expansions = value["expanded_states"] if value["group"] == "learned_model_search" else "—"
                lines.append(f"| {name} | {value['successes']}/{value['tasks']} | {value['historical_success']}/{value['historical_tasks']} | {value['new_success']}/{value['new_tasks']} | {value['model_transitions']} | {expansions} | {steps} |")
        reference = summary.get("observed", summary.get("search", summary.get("gate_counterfactual")))["dijkstra_reference"]
        lines += ["", f"同一观察图上的 Dijkstra 参照：{len(reference)}/{len(reference)}，平均路径 {np.mean([r['steps'] for r in reference]):.2f} 条边，累计展开 {sum(r['expansions'] for r in reference)} 个节点。它读取显式观察图，不能把其节点展开与神经模型转移计数当作同等FLOPs。",
                  "", "不同方法成功子集不同时，成功路径均值不能直接当成配对路径质量结论。精确目标距离过滤另作为特权上界，不能与无该信息的模型内搜索混合。它要求已观察图上的目标距离，因此不属于学习算法的泛化证明。"]
    if "census" in summary:
        lines += ["", "## 与目标无关的一步普查", "", "| 条件 | G假阳性 | G漏报 | 正确转移检索 |", "| --- | ---: | ---: | ---: |"]
        for row in summary["census"]["conditions"]:
            c = row["counts"]
            lines.append(f"| {row['condition']['name']} | {c['gate_false_positive']} | {c['gate_false_negative']} | {c['runtime_correct_targets']}/{c['observed_actions_checked']} |")
        lines += ["", "普查覆盖已知原型和已观察动作，不覆盖任意离流形潜状态或未见环境。审计标签没有进入规划器。"]
    if "gate_counterfactual" in summary:
        lines += ["", "## 门控错误与预算的反事实", "",
                  "选择性修复使用已有观察图标签，目标由全局普查确定，不使用评测路径。该轮是固定开发查询上的因果定位，CPU明确执行，不直接与先前CUDA计时比较。",
                  "", "| 条件 | 修复后FP/FN | 申请改变的分数项 | 非目标分数最大数值变化 |", "| --- | ---: | ---: | ---: |"]
        for name, row in summary["gate_counterfactual"]["rows"].items():
            repair = row["gate_repair"]
            if repair:
                lines.append(f"| {name} | {repair['after']['false_positive']}/{repair['after']['false_negative']} | {repair['requested_score_entries']} | {repair['max_unrequested_runtime_score_change']:.3g} |")
        lines += ["", "成功率100%仍可能掩盖未修复的模型错误，例如精度修复保留漏报、只修复无出边状态仍可留下其他假阳性。因此查询成绩与模型完整性必须分别报告。"]
    lines += ["", "## 理论与后续工作", "",
              "对 D=QB，最小 one-hot 逆回归平方误差为 m-rank(D)，均方分母为 m²。不可消除的回归残差不自动导致导航失败；具体的双 hub 反例才说明策略层面的失效。",
              "", "精确逆的固定查询可写成 B⁺(e_goal-e_start)，与已有[电流路由](https://arxiv.org/abs/0909.2859)相关。当前不主张电流路由本身的新颖性；CML 的机制联系与算法改进还需要针对性先行工作核验。",
              "", "各维度、原经验图与有向边界的完成状态以本报告输入和持续研究记录为准。仍需用更大规模的独立图、计算预算曲线与新方法组合验证研究主张；结构学习及连续/视觉执行可作为后续扩展。有限图100%不代表真实机器人100%。",
              "", "## 审计", "", f"重新检查的任务记录：{dict(summary['checked_tasks'])}。",
              "输入指纹见 input_hashes.json，检查结果见 verification.json；本报告源码快照位于 source/。"]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
