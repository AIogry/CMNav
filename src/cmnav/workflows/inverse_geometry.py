"""Reproducible inverse-geometry studies through the common experiment entry."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from time import perf_counter
import uuid

import numpy as np

from cmnav.analysis.inverse_geometry import inverse_geometry, parallel_route_prediction
from cmnav.data.graph_benchmarks import build_benchmark
from cmnav.evaluation.goal_queries import evaluate_goal_queries, shortest_step_distances
from cmnav.planning.goal_queries import rollout_goal_query
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def run_ideal_study(protocol_path: Path, output: Path) -> dict:
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("schema") != "cmnav.inverse_geometry_protocol.v1":
        raise ValueError("Unsupported inverse-geometry protocol")
    if not protocol.get("graphs") or not protocol.get("encodings"):
        raise ValueError("Explicit graph and encoding conditions are required")
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    state = {"status": "running", "scope": protocol["scope"],
             "started_at": datetime.now(timezone.utc).isoformat(),
             "protocol_source": str(protocol_path.resolve()), "protocol_sha256": sha256_file(protocol_path),
             "python": platform.python_version(), "numpy": np.__version__, "conditions": []}
    atomic_write_json(output / "manifest.json", state)
    started = perf_counter()
    try:
        for index, spec in enumerate(protocol["graphs"]):
            graph = build_benchmark(spec)
            directory = output / f"graph_{index:03d}"
            directory.mkdir()
            atomic_write_json(directory / "graph.json", graph.to_dict())
            distances = shortest_step_distances(graph)
            for encoding in protocol["encodings"]:
                name = encoding["name"]
                if name == "identity":
                    q = np.eye(graph.n_states)
                elif name in {"gaussian_full", "gaussian_reduced"}:
                    dim = (graph.n_states + encoding.get("extra_dimensions", 0) if name == "gaussian_full"
                           else min(encoding["dimension"], graph.n_states - 1))
                    q = np.random.default_rng(encoding["seed"]).normal(size=(dim, graph.n_states))
                else:
                    raise ValueError(f"Unknown encoding: {name}")
                inverse, geometry = inverse_geometry(graph, q, rcond=protocol["rcond"])
                target = directory / name
                target.mkdir()
                np.savez_compressed(target / "model.npz", Q=q, V=q @ graph.incidence(), W=inverse)
                atomic_write_json(target / "geometry.json", geometry)
                conditions = {}
                for reference in ("current", "initial"):
                    evaluation = evaluate_goal_queries(graph, q, inverse, reference=reference, distances=distances)
                    atomic_write_json(target / f"{reference}.json", evaluation)
                    conditions[reference] = evaluation["summary"]
                condition = {"graph_index": index, "graph_spec": spec, "family": graph.family,
                             "states": graph.n_states, "actions": len(graph.edges), "encoding": name,
                             "bidirected": graph.bidirected, "geometry": geometry,
                             "methods": conditions, "result_directory": str(target.resolve())}
                if graph.family == "parallel_routes":
                    mapping = graph.metadata.get("old_to_new", list(range(graph.n_states)))
                    condition["analytic_hub_prediction"] = parallel_route_prediction(spec["branches"], spec["length"])
                    condition["hub_traces"] = {reference: rollout_goal_query(
                        graph, q, inverse, mapping[0], mapping[2], reference=reference, trace=True)
                        for reference in ("current", "initial")}
                state["conditions"].append(condition)
                atomic_write_json(output / "manifest.json", state)
                print(json.dumps({"graph": index, "family": graph.family, "encoding": name,
                                  "current": conditions["current"]["success_rate"],
                                  "initial": conditions["initial"]["success_rate"]}), flush=True)
        state.update(status="completed", elapsed_seconds=perf_counter() - started,
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
        return state
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                     elapsed_seconds=perf_counter() - started)
        atomic_write_json(output / "manifest.json", state)
        raise


def ideal_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    output = args.output or Path("outputs/inverse_geometry") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    run_ideal_study(args.protocol, output)
    print(f"Inverse-geometry results: {output.resolve()}")
    return 0


def trained_main(argv: list[str] | None = None) -> int:
    """Train the current GCML implementation, then freeze it for interventions."""
    import torch
    from cmnav.data.graph_walks import balanced_edge_walks
    from cmnav.evaluation.inverse_interventions import evaluate_inverse_interventions
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner

    parser = argparse.ArgumentParser(description=trained_main.__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.trained_inverse_protocol.v1":
        raise ValueError("Unsupported trained-inverse protocol")
    device = torch.device(protocol["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device is unavailable; no silent CPU fallback")
    reference_path = Path(protocol["algorithm_reference"])
    reference = json.loads(reference_path.read_text())
    output = args.output or Path("outputs/inverse_geometry_trained") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    atomic_write_json(output / "algorithm_reference.json", reference)
    archive_package_sources(output / "source")
    state = {"status": "running", "scope": protocol["scope"], "conditions": [],
             "protocol_source": str(args.protocol.resolve()), "protocol_sha256": sha256_file(args.protocol),
             "algorithm_reference_sha256": sha256_file(reference_path),
             "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
             "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
             "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", state)
    print(f"Trained inverse study: {output.resolve()}", flush=True)
    started = perf_counter()
    try:
        for index, spec in enumerate(protocol["graphs"]):
            graph = build_benchmark(spec)
            distances = shortest_step_distances(graph)
            pairs = [(int(s), int(g)) for s, g in zip(*np.where(distances > 0))]
            task_rng = np.random.default_rng(protocol["planning"]["task_seed"] + index)
            indices = task_rng.choice(len(pairs), min(protocol["planning"]["tasks"], len(pairs)), replace=False)
            native_tasks = [pairs[int(i)] for i in indices]
            closed_tasks = None
            cohort_description = {"native": "uniform_reachable_pairs", "closed_loop": "all_reachable_pairs"}
            if protocol.get("task_sampling"):
                from cmnav.data.graph_queries import stratified_queries
                sampling = protocol["task_sampling"]
                native_tasks, native_description = stratified_queries(distances, sampling["bins"], sampling["native_per_bin"], sampling["seed"] + index)
                closed_tasks, closed_description = stratified_queries(distances, sampling["bins"], sampling["closed_per_bin"], sampling["seed"] + 1000 + index)
                cohort_description = {"native": native_description, "closed_loop": closed_description}
            # The known counterexample query is an explicit diagnostic cohort,
            # retained separately from random-pair summaries in raw task records.
            if graph.family == "parallel_routes" and (0, 2) not in native_tasks:
                native_tasks = [(0, 2)] + native_tasks
            for dimension in protocol["dimensions"]:
                for seed in protocol["seeds"]:
                    directory = output / f"graph_{index:03d}_d{dimension}_seed{seed}"
                    directory.mkdir()
                    atomic_write_json(directory / "graph.json", graph.to_dict())
                    atomic_write_json(directory / "native_tasks.json", {"tasks": native_tasks,
                                      "includes_explicit_counterexample": graph.family == "parallel_routes"})
                    atomic_write_json(directory / "cohort.json", {"description": cohort_description, "closed_loop_tasks": closed_tasks})
                    walks = balanced_edge_walks(graph.n_states, graph.edges, visits_per_edge=protocol["visits_per_edge"],
                                                trajectory_length=protocol["trajectory_length"], seed=seed)
                    atomic_write_json(directory / "walks.json", walks)
                    model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=dimension,
                                                         seed=seed, device=device, reference_metadata=reference)
                    training = model.fit([row["transitions"] for row in walks["trajectories"]],
                              epochs=protocol["epochs"], progress_callback=lambda record: print(json.dumps({
                                  "graph": index, "dimension": dimension, "seed": seed, "epoch": record["epoch"],
                                  "prediction_mse": record["prediction_mse"]}), flush=True)
                              if record["epoch"] % 20 == 0 else None)
                    atomic_write_json(directory / "training.json", training)
                    torch.save(model.state_dict(), directory / "model.pt")
                    q, v, w, g = [getattr(model, name).cpu().numpy().astype(np.float64) for name in ("Q", "V", "W", "G")]
                    inverse, geometry = inverse_geometry(graph, q, w, rcond=protocol["rcond"])
                    np.savez_compressed(directory / "matrices.npz", Q=q, V=v, W=w, G=g, W_minimum_norm=inverse)
                    geometry["training_diagnostics"] = model.training_diagnostics()
                    geometry["epochs"] = model.epochs_completed
                    geometry["consumed_transitions"] = model.updates
                    atomic_write_json(directory / "geometry.json", geometry)
                    closed_loop = {}
                    for readout_name, readout in (("raw", w), ("minimum_norm", inverse)):
                        for reference_name in ("current", "initial"):
                            name = readout_name + "_" + reference_name
                            result = evaluate_goal_queries(graph, q, readout, reference=reference_name, distances=distances, tasks=closed_tasks)
                            atomic_write_json(directory / (name + ".json"), result)
                            closed_loop[name] = result["summary"]
                    interventions = evaluate_inverse_interventions(model, graph, inverse, native_tasks,
                                      protocol["interventions"], protocol["planning"], directory)
                    record = {"graph_index": index, "graph_spec": spec, "dimension": dimension, "seed": seed,
                              "directory": str(directory.resolve()), "geometry": geometry,
                              "closed_loop": closed_loop, "native_gcml": interventions}
                    state["conditions"].append(record)
                    atomic_write_json(output / "manifest.json", state)
                    print(json.dumps({"finished_graph": index, "dimension": dimension, "seed": seed,
                                      "closed_loop": {k: v["success_rate"] for k, v in closed_loop.items()}}), flush=True)
        state.update(status="completed", elapsed_seconds=perf_counter() - started,
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter() - started)
        atomic_write_json(output / "manifest.json", state)
        raise
    print(f"Trained inverse results: {output.resolve()}")
    return 0


def observed_graph_main(argv: list[str] | None = None) -> int:
    """Apply the same interventions to a frozen, previously observed navigation graph."""
    import torch
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.evaluation.inverse_interventions import evaluate_inverse_interventions
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.runtime.gcml_artifacts import load_checkpoint

    parser = argparse.ArgumentParser(description=observed_graph_main.__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.observed_inverse_protocol.v1":
        raise ValueError("Unsupported observed-graph inverse protocol")
    paths = {key: Path(value).resolve() for key, value in protocol["inputs"].items()}
    input_hashes = {key: sha256_file(path) for key, path in paths.items()}
    checkpoint_manifest = json.loads(paths["checkpoint_manifest"].read_text())
    if checkpoint_manifest["status"] != "completed" or checkpoint_manifest["checkpoint_hashes"][protocol["checkpoint_variant"]] != input_hashes["checkpoint"]:
        raise ValueError("Observed graph checkpoint is not a verified completed artifact")
    device = torch.device(protocol["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    graph_data = json.loads(paths["graph"].read_text())
    graph = BenchmarkGraph(len(graph_data["positions"]), tuple(map(tuple, graph_data["edges"])),
                           "observed_mp3d_graph", {"source": str(paths["graph"]), "graph_kind": graph_data["kind"]})
    model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(paths["checkpoint"]), device=device)
    if model.n_states != graph.n_states or model.edges != graph.edges:
        raise ValueError("Frozen model and observed graph vocabularies differ")
    distances = shortest_step_distances(graph)
    old = json.loads(paths["historical_tasks"].read_text())["payload"]["evaluation"]
    historical = [(row["coverage"]["start_node"], row["coverage"]["goal_node"]) for row in old]
    pairs = [(int(s), int(g)) for s, g in zip(*np.where(distances > 0)) if (int(s), int(g)) not in historical]
    rng = np.random.default_rng(protocol["task_seed"])
    selected, buckets = [], []
    for lower, upper in protocol["distance_bins"]:
        eligible = [(s, g) for s, g in pairs if lower <= distances[s, g] <= upper]
        count = min(protocol["pairs_per_bin"], len(eligible))
        chosen = [eligible[int(i)] for i in rng.choice(len(eligible), count, replace=False)] if count else []
        selected.extend(chosen)
        buckets.append({"lower": lower, "upper": upper, "eligible": len(eligible), "selected": len(chosen)})
    if len(set(selected)) != len(selected):
        raise ValueError("Distance bins overlap and create duplicate evaluation pairs")
    tasks = historical + selected
    output = args.output or Path("outputs/observed_inverse_geometry") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    atomic_write_json(output / "graph.json", graph.to_dict())
    archive_package_sources(output / "source")
    atomic_write_json(output / "tasks.json", {"historical": historical, "new_stratified": selected,
                      "bins": buckets, "graph_reachable_distinct_pairs": len(pairs) + len(set(historical)),
                      "graph_unreachable_pairs": int((distances < 0).sum()),
                      "selection_uses_graph_distances_for_stratification_only": True})
    state = {"status": "running", "scope": protocol["scope"], "input_hashes": input_hashes,
             "inputs": {key: str(path) for key, path in paths.items()}, "protocol_sha256": sha256_file(args.protocol),
             "started_at": datetime.now(timezone.utc).isoformat(), "bidirected": graph.bidirected,
             "n_states": graph.n_states, "directed_actions": len(graph.edges),
             "dimension": model.dimension, "torch": torch.__version__, "device": str(device)}
    atomic_write_json(output / "manifest.json", state)
    print(f"Observed graph intervention study: {output.resolve()}", flush=True)
    started = perf_counter()
    try:
        q, w = model.Q.cpu().numpy().astype(np.float64), model.W.cpu().numpy().astype(np.float64)
        inverse, geometry = inverse_geometry(graph, q, w, rcond=protocol["rcond"])
        atomic_write_json(output / "geometry.json", geometry)
        np.savez_compressed(output / "matrices.npz", Q=q, W=w, W_minimum_norm=inverse)
        closed = {}
        for readout_name, readout in (("raw", w), ("minimum_norm", inverse)):
            for reference in ("current", "initial"):
                name = readout_name + "_" + reference
                result = evaluate_goal_queries(graph, q, readout, reference=reference, distances=distances, tasks=tasks)
                atomic_write_json(output / (name + ".json"), result)
                closed[name] = result["summary"]
                print(json.dumps({"closed_loop": name, "success": result["summary"]["success_rate"]}), flush=True)
        if protocol.get("oracle_distance_control", False):
            result = evaluate_goal_queries(graph, q, w, reference="current", distances=distances,
                                            tasks=tasks, oracle_guard=True)
            atomic_write_json(output / "oracle_distance_guard.json", result)
            closed["oracle_distance_guard"] = result["summary"]
            print(json.dumps({"privileged_reference": "oracle_distance_guard", "success": result["summary"]["success_rate"]}), flush=True)
        native = evaluate_inverse_interventions(model, graph, inverse, tasks, protocol["interventions"], protocol["planning"], output)
        search_results = []
        if protocol.get("search_conditions"):
            from cmnav.evaluation.inverse_interventions import evaluate_model_search
            search_results = evaluate_model_search(model, graph, inverse, tasks, protocol["search_conditions"], output,
                                                   transition_budget=protocol["search_transition_budget"])
        if any(sha256_file(paths[key]) != digest for key, digest in input_hashes.items()):
            raise RuntimeError("An input changed during frozen observed-graph evaluation")
        state.update(status="completed", closed_loop=closed, native_gcml=native, learned_model_search=search_results,
                     elapsed_seconds=perf_counter() - started, finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter() - started)
        atomic_write_json(output / "manifest.json", state)
        raise
    print(f"Observed graph results: {output.resolve()}")
    return 0


def census_main(argv: list[str] | None = None) -> int:
    """Check every known node/action of a frozen model without planning tasks."""
    import torch
    from cmnav.data.graph_benchmarks import BenchmarkGraph
    from cmnav.evaluation.inverse_interventions import inverse_intervention_tensors
    from cmnav.evaluation.learned_model_audit import audit_learned_model
    from cmnav.methods.gcml import GenerativeCognitiveMapLearner
    from cmnav.runtime.gcml_artifacts import load_checkpoint

    parser = argparse.ArgumentParser(description=census_main.__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.model_census_protocol.v1":
        raise ValueError("Unsupported census protocol")
    paths = {key: Path(value).resolve() for key, value in protocol["inputs"].items()}
    hashes = {key: sha256_file(path) for key, path in paths.items()}
    checkpoint_manifest = json.loads(paths["checkpoint_manifest"].read_text())
    if checkpoint_manifest["status"] != "completed" or checkpoint_manifest["checkpoint_hashes"][protocol["checkpoint_variant"]] != hashes["checkpoint"]:
        raise ValueError("Frozen checkpoint identity or completion is not verified")
    data = json.loads(paths["graph"].read_text())
    graph = BenchmarkGraph(len(data["positions"]), tuple(map(tuple, data["edges"])), "observed_graph")
    model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(paths["checkpoint"]), device=protocol["device"])
    inverse, _ = inverse_geometry(graph, model.Q.cpu().numpy())
    originals, fitted = inverse_intervention_tensors(model, graph, inverse)
    output = args.output or Path("outputs/model_census") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    state = {"status": "running", "inputs": {k: str(v) for k, v in paths.items()}, "input_hashes": hashes,
             "device": str(model.device), "torch": torch.__version__, "conditions": [],
             "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", state)
    try:
        for condition in protocol["conditions"]:
            for name, value in fitted.items():
                setattr(model, name, value if condition.get(name, False) else originals[name])
            audit = audit_learned_model(model, graph)
            atomic_write_json(output / (condition["name"] + ".json"), audit)
            state["conditions"].append({"condition": condition, "counts": audit["counts"],
                                        "matches": audit["matches_observed_graph_under_tested_retrieval"]})
            print(json.dumps(state["conditions"][-1]), flush=True)
        if any(sha256_file(paths[key]) != digest for key, digest in hashes.items()):
            raise RuntimeError("Census source inputs changed")
        state.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        atomic_write_json(output / "manifest.json", state)
        raise
    print(f"Model census: {output.resolve()}")
    return 0
