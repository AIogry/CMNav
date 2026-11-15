"""Ideal-model factorial control for flow sign and query-reference consistency."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid

import numpy as np

from cmnav.data.graph_benchmarks import build_benchmark
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.nonnegative_inverse_protocol.v1":
        raise ValueError("Unsupported nonnegative-inverse protocol")
    output = args.output or Path("outputs/nonnegative_inverse") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    manifest = {"status": "running", "protocol_sha256": sha256_file(args.protocol), "conditions": [],
                "scope": protocol["scope"], "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", manifest)
    print(f"Nonnegative inverse study: {output.resolve()}", flush=True)
    try:
        for index, spec in enumerate(protocol["graphs"]):
            graph = build_benchmark(spec)
            directory = output / f"graph_{index:03d}"
            directory.mkdir()
            atomic_write_json(directory / "graph.json", graph.to_dict())
            rng = np.random.default_rng(spec.get("encoding_seed", protocol["seed"] + index))
            q = rng.normal(size=(graph.n_states + 8, graph.n_states))
            incidence = graph.incidence()
            forward = q @ incidence
            linear = np.linalg.pinv(forward, rcond=protocol["rcond"])
            nonlinear = NonnegativeDisplacementInverse(forward, rcond=protocol["rcond"])
            distances = shortest_step_distances(graph)
            pairs = [(int(s), int(g)) for s, g in np.argwhere(distances > 0)]
            chosen = rng.choice(len(pairs), min(protocol["pairs_per_graph"], len(pairs)), replace=False)
            tasks = [pairs[int(i)] for i in chosen]
            if graph.family == "parallel_routes" and (0, 2) not in tasks:
                tasks = [(0, 2)] + tasks
            atomic_write_json(directory / "tasks.json", {"tasks": tasks})
            np.savez_compressed(directory / "model.npz", Q=q, V=forward, W=linear)
            outgoing = graph.outgoing()
            cache, cache_records = {}, []
            rows = []
            for solver in ("linear", "nonnegative"):
                for reference in ("current", "initial"):
                    records = []
                    for start, goal in tasks:
                        current = start
                        nodes, actions = [start], []
                        solve_ids = []
                        status = "step_budget_exhausted"
                        for _ in range(graph.n_states):
                            anchor = current if reference == "current" else start
                            if solver == "linear":
                                scores = linear @ (q[:, goal] - q[:, anchor])
                            else:
                                key = anchor, goal
                                if key not in cache:
                                    solved = nonlinear.solve(q[:, goal] - q[:, anchor], tolerance=protocol["tolerance"], max_iterations=protocol["max_iterations"])
                                    cache[key] = solved
                                    demand = np.zeros(graph.n_states)
                                    demand[anchor], demand[goal] = -1., 1.
                                    cache_records.append({"start": anchor, "goal": goal,
                                                          **{k: v for k, v in solved.items() if k not in {"flow", "dual_state"}},
                                                          "flow": solved["flow"].tolist(),
                                                          "dual_state": solved["dual_state"].tolist(),
                                                          "graph_conservation_error_audit_only": float(np.linalg.norm(incidence @ solved["flow"] - demand))})
                                solved = cache[key]
                                solve_ids.append([anchor, goal])
                                if not solved["converged"]:
                                    status = solved["status"]
                                    break
                                scores = solved["flow"]
                            eligible = outgoing[current]
                            if not eligible:
                                status = "no_outgoing"
                                break
                            action = max(eligible, key=lambda a: (float(scores[a]), -a))
                            if solver == "nonnegative" and scores[action] <= protocol["positive_threshold"]:
                                status = "no_positive_flow"
                                break
                            current = graph.edges[action][1]
                            actions.append(action)
                            nodes.append(current)
                            if current == goal:
                                status = "goal_reached"
                                break
                            if current in nodes[:-1]:
                                status = "cycle"
                                break
                        records.append({"start": start, "goal": goal, "success": current == goal, "status": status,
                                        "actions": actions, "nodes": nodes, "solve_keys": solve_ids,
                                        "logical_solver_iterations": sum(cache[key]["iterations"] for key in set(map(tuple, solve_ids))),
                                        "shortest_steps_audit_only": int(distances[start, goal])})
                    counts = Counter(row["status"] for row in records)
                    name = solver + "_" + reference
                    atomic_write_json(directory / (name + ".json"), {"tasks": records, "status_counts": dict(counts)})
                    rows.append({"method": name, "successes": sum(row["success"] for row in records), "tasks": len(records), "counts": dict(counts)})
            atomic_write_json(directory / "solves.json", {"queries": cache_records,
                               "reuse_note": "Identical displacement solves cached across the two execution policies; logical per-policy solve_keys retained, no claim of equal compute.",
                               "logical_cost": "sum iterations for unique solve keys within each task; cross-task or cross-policy cache reuse not credited",
                               "setup_seconds": nonlinear.setup_seconds})
            condition = {"graph_index": index, "graph_spec": spec, "bidirected": graph.bidirected,
                         "states": graph.n_states, "actions": len(graph.edges), "forward_rank": nonlinear.rank,
                         "methods": rows, "directory": str(directory.resolve())}
            manifest["conditions"].append(condition)
            atomic_write_json(output / "manifest.json", manifest)
            print(json.dumps(condition), flush=True)
        manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", manifest)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_write_json(output / "manifest.json", manifest)
        raise
    return 0


def observed_main(argv: list[str] | None = None) -> int:
    """Use a constrained inverse as an explicit score provider in native GCML."""
    import gzip
    import torch
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash, tensor_state

    parser = argparse.ArgumentParser(description=observed_main.__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.observed_nonnegative_protocol.v1":
        raise ValueError("Unsupported observed constrained-inverse protocol")
    paths = {key: Path(value).resolve() for key, value in protocol["inputs"].items()}
    hashes = {key: sha256_file(value) for key, value in paths.items()}
    source_manifest = json.loads(paths["checkpoint_manifest"].read_text())
    if source_manifest["status"] != "completed" or source_manifest["checkpoint_hashes"]["raw"] != hashes["checkpoint"]:
        raise ValueError("Checkpoint completion/identity cannot be verified")
    source_tasks = json.loads(paths["task_manifest"].read_text())
    if source_tasks["status"] != "completed" or source_tasks["input_hashes"]["graph"] != hashes["graph"]:
        raise ValueError("Task cohort belongs to another graph or incomplete run")
    graph_data = json.loads(paths["graph"].read_text())
    graph = BenchmarkGraph(len(graph_data["positions"]), tuple(map(tuple, graph_data["edges"])), "observed_mp3d_graph")
    model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(paths["checkpoint"]), device=protocol["device"])
    if model.n_states != graph.n_states or model.edges != graph.edges:
        raise ValueError("Model and graph vocabularies differ")
    task_data = json.loads(paths["tasks"].read_text())
    tasks = [tuple(pair) for pair in task_data["historical"] + task_data["new_stratified"]]
    if len(tasks) != len(set(tasks)) or any(s == g for s, g in tasks):
        raise ValueError("Invalid frozen task identities")
    source_rows = source_tasks.get("native_gcml") or source_tasks.get("learned_model_search")
    if not source_rows or tasks != [(row["start"], row["goal"]) for row in source_rows[0]["task_results"]]:
        raise ValueError("Frozen task file disagrees with its completed source results")
    q = model.Q.cpu().numpy().astype(np.float64)
    forward = q @ graph.incidence()
    # Goal-independent consistency/calibration from previously observed edges.
    # The solver sees only this matrix and the goal displacement.
    model.V = torch.as_tensor(forward, device=model.device, dtype=model.Q.dtype)
    labels = torch.zeros((model.n_edges, model.n_states), device=model.device)
    for action, (source, _) in enumerate(graph.edges):
        labels[action, source] = 1.
    model.G = (labels.double() @ torch.linalg.pinv(model.Q.double(), rtol=protocol["rcond"])).float()
    solver = NonnegativeDisplacementInverse(forward, rcond=protocol["rcond"])
    frozen_hash = parameter_hash(model)
    output = args.output or Path("outputs/nonnegative_inverse_observed") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    atomic_write_json(output / "tasks.json", task_data)
    atomic_write_json(output / "graph.json", graph.to_dict())
    archive_package_sources(output / "source")
    torch.save(tensor_state(model), output / "calibrated_model.pt")
    np.savez_compressed(output / "solver_model.npz", Q=q, V=forward)
    state = {"status": "running", "scope": protocol["scope"], "input_hashes": hashes,
             "inputs": {key: str(value) for key, value in paths.items()},
             "protocol_sha256": sha256_file(args.protocol), "calibrated_parameter_hash": frozen_hash,
             "device": str(model.device), "torch": torch.__version__, "solver_rank": solver.rank,
             "solver_setup_seconds": solver.setup_seconds, "tasks": [],
             "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", state)
    print(f"Observed nonnegative inverse: {output.resolve()}", flush=True)
    try:
        outgoing = graph.outgoing()
        incidence = graph.incidence()
        with gzip.open(output / "tasks.jsonl.gz", "xt", encoding="utf-8") as stream:
            for index, (start, goal) in enumerate(tasks):
                solved = solver.solve(q[:, goal] - q[:, start], tolerance=protocol["tolerance"], max_iterations=protocol["max_iterations"])
                serial_solve = {key: value for key, value in solved.items() if key not in {"flow", "dual_state"}}
                serial_solve.update(flow=solved["flow"].tolist(), dual_state=solved["dual_state"].tolist())
                demand = np.zeros(graph.n_states)
                demand[start], demand[goal] = -1., 1.
                serial_solve["graph_conservation_error_audit_only"] = float(np.linalg.norm(incidence @ solved["flow"] - demand))
                plan = None
                audit = None
                if solved["converged"]:
                    model.reset_planning_rng(protocol["planning_seed"] + index)
                    _, plan = model.plan_with_diagnostics(start, goal, outgoing[start], [1.] * len(graph.edges),
                              candidates=1, horizon=2 * graph.n_states, noise_scale=0,
                              affordance_mode="learned", first_step_affordance_mode="observed_graph",
                              utility_reference="initial", fixed_utilities=torch.as_tensor(solved["flow"], device=model.device, dtype=torch.float32),
                              noise_schedule="indexed_full")
                    selected = plan["selected_candidate_id"]
                    if selected is not None:
                        audit = audit_graph_actions(plan["candidates"][selected]["actions"], start, goal, graph.edges, [1.] * len(graph.edges))
                success = audit is not None and audit["graph_arrived"]
                row = {"start": start, "goal": goal, "success": success,
                       "solver_converged": solved["converged"], "iterations": solved["iterations"],
                       "solver_seconds": solved["seconds"], "model_transitions": plan["model_transitions"] if plan else 0,
                       "status": "goal_reached" if success else solved["status"] if not solved["converged"] else plan["branch"],
                       "steps": audit["action_count"] if success else None}
                stream.write(json.dumps({"task": row, "solver": serial_solve, "planning": plan, "audit": audit}, allow_nan=False) + "\n")
                state["tasks"].append(row)
                atomic_write_json(output / "manifest.json", state)
                if (index + 1) % 10 == 0:
                    print(json.dumps({"tasks": index + 1, "successes": sum(r["success"] for r in state["tasks"])}), flush=True)
        if parameter_hash(model) != frozen_hash or any(sha256_file(paths[key]) != digest for key, digest in hashes.items()):
            raise RuntimeError("A model or source input changed during constrained planning")
        state.update(status="completed", successes=sum(row["success"] for row in state["tasks"]),
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_write_json(output / "manifest.json", state)
        raise
    return 0


def sampling_main(argv: list[str] | None = None) -> int:
    """Paired noisy sampling with/without model-derived positive-flow support."""
    import gzip
    import torch
    from collections import deque
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.evaluation.gcml_diagnostics import audit_graph_actions
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash

    parser = argparse.ArgumentParser(description=sampling_main.__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.flow_sampling_protocol.v1":
        raise ValueError("Unsupported flow sampling protocol")
    source = Path(protocol["source_run"]).resolve()
    manifest = json.loads((source / "manifest.json").read_text())
    if manifest["status"] != "completed":
        raise ValueError("Source flow study has not completed")
    files = [source / name for name in ("manifest.json", "graph.json", "tasks.jsonl.gz", "calibrated_model.pt")]
    hashes = {str(path): sha256_file(path) for path in files}
    data = json.loads((source / "graph.json").read_text())
    graph = BenchmarkGraph(data["n_states"], tuple(map(tuple, data["edges"])), data["family"])
    model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(source / "calibrated_model.pt"), device=protocol["device"])
    frozen_hash = parameter_hash(model)
    if frozen_hash != manifest["calibrated_parameter_hash"]:
        raise ValueError("Calibrated source model identity changed")
    with gzip.open(source / "tasks.jsonl.gz", "rt", encoding="utf-8") as stream:
        sources = [json.loads(line) for line in stream]
    if [(r["task"]["start"], r["task"]["goal"]) for r in sources] != [(r["start"], r["goal"]) for r in manifest["tasks"]]:
        raise ValueError("Source flow task cohort changed")
    output = args.output or Path("outputs/flow_supported_sampling") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    state = {"status": "running", "source_run": str(source), "input_hashes": hashes,
             "parameter_hash": frozen_hash, "conditions": [], "support_audits": [],
             "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", state)
    outgoing = graph.outgoing()
    print(f"Flow-supported sampling: {output.resolve()}", flush=True)
    try:
        for condition in protocol["conditions"]:
            for seed in protocol["seeds"]:
                counters = Counter()
                tasks = []
                filename = f"{condition['name']}_seed{seed}.jsonl.gz"
                with gzip.open(output / filename, "xt", encoding="utf-8") as stream:
                    for index, record in enumerate(sources):
                        start, goal = record["task"]["start"], record["task"]["goal"]
                        solve = record["solver"]
                        flow = np.asarray(solve["flow"], dtype=np.float64)
                        support = flow > protocol["positive_threshold"]
                        plan = None
                        audits = []
                        if solve["converged"]:
                            model.reset_planning_rng(seed + index)
                            _, plan = model.plan_with_diagnostics(start, goal, outgoing[start], [1.] * len(graph.edges),
                                candidates=protocol["candidates"], horizon=2 * graph.n_states,
                                noise_scale=condition["noise_scale"], proposal=condition.get("proposal", "utility"),
                                utility_reference="initial", fixed_utilities=torch.as_tensor(flow, device=model.device, dtype=torch.float32),
                                global_action_mask=torch.as_tensor(support, device=model.device) if condition["support_mask"] else None,
                                affordance_mode="learned", first_step_affordance_mode="observed_graph", noise_schedule="indexed_full")
                            audits = [audit_graph_actions(c["actions"], start, goal, graph.edges, [1.] * len(graph.edges)) for c in plan["candidates"]]
                        selected = plan["selected_candidate_id"] if plan else None
                        success = selected is not None and audits[selected]["graph_arrived"]
                        unique = len({tuple(c["actions"]) for c, a in zip(plan["candidates"], audits) if a["graph_arrived"]}) if plan else 0
                        reached = sum(a["graph_arrived"] for a in audits)
                        counters["successes"] += int(success)
                        counters["generated_candidates"] += len(audits)
                        counters["requested_candidates"] += protocol["candidates"]
                        counters["goal_candidates"] += reached
                        counters["invalid_candidates"] += sum(not a["continuous_valid"] for a in audits)
                        counters["tasks_with_multiple_routes"] += int(unique > 1)
                        counters["model_transitions"] += plan["model_transitions"] if plan else 0
                        task = {"start": start, "goal": goal, "success": success,
                                "goal_candidates": reached, "distinct_goal_routes": unique,
                                "model_transitions": plan["model_transitions"] if plan else 0}
                        tasks.append(task)
                        stream.write(json.dumps({"task": task, "planning": plan, "audits": audits}, allow_nan=False) + "\n")
                state["conditions"].append({"condition": condition, "seed": seed, "counts": dict(counters),
                                            "tasks": tasks, "file": filename})
                atomic_write_json(output / "manifest.json", state)
                print(json.dumps({"condition": condition["name"], "seed": seed, "counts": dict(counters)}), flush=True)
        # These labels are consulted only after every sampling decision above.
        # They do not repair the support or select a candidate.
        for record in sources:
            start, goal = record["task"]["start"], record["task"]["goal"]
            support = np.asarray(record["solver"]["flow"]) > protocol["positive_threshold"]
            neighbors = [[] for _ in range(graph.n_states)]
            for action, (s, t) in enumerate(graph.edges):
                if support[action]:
                    neighbors[s].append(t)
            reachable, queue = {start}, deque([start])
            while queue:
                node = queue.popleft()
                for target in neighbors[node]:
                    if target not in reachable:
                        reachable.add(target); queue.append(target)
            indegree = {node: 0 for node in reachable}
            for node in reachable:
                for target in neighbors[node]:
                    indegree[target] += 1
            queue = deque(node for node in reachable if indegree[node] == 0)
            removed = 0
            while queue:
                node = queue.popleft(); removed += 1
                for target in neighbors[node]:
                    indegree[target] -= 1
                    if indegree[target] == 0:
                        queue.append(target)
            state["support_audits"].append({"start": start, "goal": goal, "goal_reachable": goal in reachable,
                       "reachable_support_is_acyclic": removed == len(reachable),
                       "non_goal_terminals": sorted(node for node in reachable if node != goal and not neighbors[node]),
                       "support_actions": int(support.sum()), "audit_used_for_planning": False})
        if parameter_hash(model) != frozen_hash or any(sha256_file(Path(p)) != digest for p, digest in hashes.items()):
            raise RuntimeError("Sampling model or source changed")
        state.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_write_json(output / "manifest.json", state)
        raise
    return 0
