"""Train regional CML banks and compare graph/CML/GCML portal planning."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from time import perf_counter
import uuid

import numpy as np
import torch

from cmnav.analysis.inverse_geometry import inverse_geometry
from cmnav.data.graph_benchmarks import BenchmarkGraph, build_benchmark
from cmnav.data.graph_partitions import partition_graph, build_portal_interface, audit_portal_interface, regional_replay
from cmnav.data.graph_queries import stratified_queries
from cmnav.data.graph_walks import balanced_edge_walks
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.evaluation.inverse_interventions import inverse_intervention_tensors
from cmnav.evaluation.partitioned_cml import evaluate_partitioned_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import tensor_state, parameter_hash, load_checkpoint
from cmnav.runtime.source_snapshot import archive_package_sources


def _variants(model):
    if model is None:
        return None
    started = perf_counter()
    graph = BenchmarkGraph(model.n_states, model.edges, "model_vocabulary")
    inverse, geometry = inverse_geometry(graph, model.Q.detach().cpu().numpy())
    raw, fitted = inverse_intervention_tensors(model, graph, inverse)
    return {"raw": raw, "WVG": {**raw, **fitted}, "geometry": geometry,
            "calibration_seconds": perf_counter()-started}


def _activate(model, variants, name):
    if model is not None:
        for key, value in variants[name].items():
            setattr(model, key, value)


def _parameters(model):
    return 0 if model is None else sum(getattr(model, k).numel() for k in ("Q", "V", "W", "G"))


def _evaluate_file(path, graph, interface, global_model, local_models, high_model, tasks, distances,
                   controller, high_method, condition, protocol):
    counts, statuses, elapsed = Counter(), Counter(), 0.
    settings = {**protocol["planning"], "reference": condition["reference"],
                "max_graph_steps": protocol["execution_steps_per_state"] * graph.n_states,
                "max_model_decisions": protocol["decisions_per_state"] * graph.n_states}
    with gzip.open(path, "xt", encoding="utf-8") as stream:
        for index, (start, goal) in enumerate(tasks):
            result = evaluate_partitioned_task(graph, interface, global_model, local_models, high_model,
                start=start, goal=goal, controller=controller, high_method=high_method, config=settings,
                seed=protocol["planning_seed"] + index)
            result["shortest_steps_audit_only"] = int(distances[start, goal])
            result["path_stretch"] = result["graph_steps"] / distances[start, goal] if result["success"] else None
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            counts.update(result["counts"])
            counts["tasks"] += 1
            counts["successes"] += int(result["success"])
            if result["success"]:
                counts["successful_graph_steps"] += result["graph_steps"]
            statuses[result["status"]] += 1
            elapsed += result["elapsed_seconds"]
    return {"controller": controller, "high_method": high_method, "counts": dict(counts),
            "statuses": dict(statuses), "elapsed_seconds": elapsed, "file": str(path.resolve()),
            "sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--source-run", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.partitioned_cml_protocol.v1":
        raise ValueError("Unsupported partitioned-CML protocol")
    if args.source_run:
        return evaluate_saved(protocol, args.source_run, args.output)
    device = torch.device(protocol["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
        torch.cuda.set_per_process_memory_fraction(protocol.get("gpu_memory_fraction", .1), device)
    reference_path = Path(protocol["algorithm_reference"])
    reference = json.loads(reference_path.read_text())
    output = args.output or Path("outputs/partitioned_cml") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    manifest = {"status": "running", "scope": protocol["scope"], "graphs": [], "flat_blocks": [], "blocks": [],
                "reference_path": str(reference_path.resolve()), "reference_sha256": sha256_file(reference_path),
                "device": str(device), "torch": torch.__version__, "numpy": np.__version__,
                "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "started_at": datetime.now(timezone.utc).isoformat()}
    atomic_write_json(output / "manifest.json", manifest)
    print(f"Partitioned CML: {output.resolve()}", flush=True)
    started = perf_counter()
    try:
        for graph_index, graph_spec in enumerate(protocol["graphs"]):
            graph = build_benchmark(graph_spec)
            directory = output / f"graph_{graph_index:03d}"
            directory.mkdir()
            atomic_write_json(directory / "graph.json", graph.to_dict())
            distances = shortest_step_distances(graph)
            tasks, selection = stratified_queries(distances, protocol["query_bins"], protocol["queries_per_bin"], protocol["task_seed"] + graph_index)
            if graph.family == "parallel_routes" and (0, 2) not in tasks:
                tasks = [(0, 2), *tasks]
                selection["additional_predeclared_counterexample"] = [0, 2]
            atomic_write_json(directory / "tasks.json", {"tasks": tasks, "selection": selection})
            partitions = []
            for spec in protocol["partitions"]:
                if spec["method"] == "room_reference" and "regions_for_audit_only" not in graph.metadata:
                    continue
                size = graph_spec.get("partition_size", spec["max_nodes"])
                partition = partition_graph(graph, spec["method"], size, protocol["partition_seed"] + graph_index)
                interface = build_portal_interface(graph, partition)
                interface_audit = audit_portal_interface(graph, interface)
                if interface_audit["portal_spurious_pairs"] or interface_audit["portal_lost_pairs"]:
                    raise RuntimeError("Portal representation failed reachability preservation")
                part_dir = directory / spec["name"]
                part_dir.mkdir()
                atomic_write_json(part_dir / "partition.json", partition)
                atomic_write_json(part_dir / "interface.json", interface)
                atomic_write_json(part_dir / "interface_audit.json", interface_audit)
                partitions.append((spec, interface, part_dir))
            manifest["graphs"].append({"graph_index": graph_index, "spec": graph_spec,
                "directory": str(directory.resolve()), "tasks": len(tasks),
                "graph_sha256": sha256_file(directory / "graph.json"), "tasks_sha256": sha256_file(directory / "tasks.json")})
            flat_interface = build_portal_interface(graph, {"regions": [list(range(graph.n_states))]})
            for seed in protocol["seeds"]:
                seed_dir = directory / f"seed_{seed}"
                seed_dir.mkdir()
                walks = balanced_edge_walks(graph.n_states, graph.edges, visits_per_edge=protocol["visits_per_edge"], seed=seed)
                atomic_write_json(seed_dir / "walks.json", walks)
                global_model = GenerativeCognitiveMapLearner(graph.n_states, graph.edges, dimension=protocol["dimension"],
                    seed=seed, device=device, reference_metadata=reference)
                initial = {name: getattr(global_model, name).clone() for name in ("Q", "V", "W", "G")}
                training_started = perf_counter()
                training = global_model.fit([r["transitions"] for r in walks["trajectories"]], epochs=protocol["epochs"])
                global_training_seconds = perf_counter()-training_started
                atomic_write_json(seed_dir / "global_training.json", training)
                torch.save(tensor_state(global_model), seed_dir / "global_model.pt")
                global_variants = _variants(global_model)
                for condition in protocol["conditions"]:
                    _activate(global_model, global_variants, condition["parameters"])
                    identity = parameter_hash(global_model)
                    methods = [_evaluate_file(seed_dir / f"{condition['name']}_{method}.jsonl.gz", graph, flat_interface,
                        global_model, [], None, tasks, distances, "global", method, condition, protocol)
                        for method in protocol["flat_methods"]]
                    if parameter_hash(global_model) != identity:
                        raise RuntimeError("Flat evaluation mutated model weights")
                    manifest["flat_blocks"].append({"graph_index": graph_index, "seed": seed, "condition": condition,
                        "global_parameter_hash": identity, "methods": methods, "global_parameters": _parameters(global_model),
                        "training_seconds": global_training_seconds, "calibration_seconds": global_variants["calibration_seconds"]})
                atomic_write_json(output / "manifest.json", manifest)
                print(json.dumps({"graph": graph_index, "seed": seed, "stage": "global_model_complete"}), flush=True)
                for spec, interface, part_dir in partitions:
                    bank_dir = part_dir / f"seed_{seed}"
                    bank_dir.mkdir()
                    replay = regional_replay(walks, interface)
                    atomic_write_json(bank_dir / "regional_replay.json", replay)
                    local_models, local_variants, local_training = [], [], []
                    local_training_seconds = 0.
                    for region, record in enumerate(interface["regions"]):
                        if not record["edges"]:
                            local_models.append(None); local_variants.append(None); local_training.append(None)
                            continue
                        model = GenerativeCognitiveMapLearner(len(record["nodes"]), record["edges"],
                            dimension=protocol["dimension"], seed=seed+region*101,
                            device=device, reference_metadata=reference)
                        model.Q = initial["Q"][:, record["nodes"]].clone()
                        model.V = initial["V"][:, record["global_actions"]].clone()
                        model.W = initial["W"][record["global_actions"]].clone()
                        model.G = initial["G"][record["global_actions"]].clone()
                        counts = Counter(a for row in replay[region] for _, a, _ in row)
                        if counts != Counter({a: protocol["visits_per_edge"] for a in range(model.n_edges)}):
                            raise RuntimeError("Regional replay does not preserve the original internal-edge quota")
                        training_started = perf_counter()
                        local_training.append(model.fit(replay[region], epochs=protocol["epochs"]))
                        local_training_seconds += perf_counter()-training_started
                        torch.save(tensor_state(model), bank_dir / f"region_{region:03d}.pt")
                        local_models.append(model)
                        local_variants.append(_variants(model))
                    atomic_write_json(bank_dir / "regional_training.json", local_training)
                    high_model = None
                    high_training_seconds = 0.
                    if interface["edges"]:
                        high_model = GenerativeCognitiveMapLearner(len(interface["port_nodes"]), interface["edges"],
                            dimension=protocol["high_dimension"], seed=seed+50003,
                            device=device, reference_metadata=reference)
                        high_walks = balanced_edge_walks(high_model.n_states, high_model.edges,
                            visits_per_edge=protocol["high_visits_per_edge"], seed=seed+50003)
                        atomic_write_json(bank_dir / "high_replay.json", high_walks)
                        training_started = perf_counter()
                        high_training = high_model.fit([r["transitions"] for r in high_walks["trajectories"]], epochs=protocol["epochs"])
                        high_training_seconds = perf_counter()-training_started
                        atomic_write_json(bank_dir / "high_training.json", high_training)
                        torch.save(tensor_state(high_model), bank_dir / "high_model.pt")
                    high_variants = _variants(high_model)
                    model_paths = list(bank_dir.glob("*.pt")) + [seed_dir / "global_model.pt"]
                    model_hashes = {str(p.resolve()): sha256_file(p) for p in model_paths}
                    stats = {**interface["stats"], "global_low_parameters": _parameters(global_model),
                             "regional_low_parameters": sum(map(_parameters, local_models)),
                             "largest_local_parameters": max(map(_parameters, local_models), default=0),
                             "high_parameters": _parameters(high_model),
                             "global_training_updates": global_model.updates,
                             "regional_training_updates": sum(m.updates for m in local_models if m is not None),
                             "high_training_updates": high_model.updates if high_model is not None else 0,
                             "global_training_seconds": global_training_seconds,
                             "regional_training_seconds": local_training_seconds,
                             "high_training_seconds": high_training_seconds,
                             "global_calibration_seconds": global_variants["calibration_seconds"],
                             "regional_calibration_seconds": sum(v["calibration_seconds"] for v in local_variants if v is not None),
                             "high_calibration_seconds": high_variants["calibration_seconds"] if high_variants is not None else 0.}
                    for condition in protocol["conditions"]:
                        _activate(global_model, global_variants, condition["parameters"])
                        _activate(high_model, high_variants, condition["parameters"])
                        for model, variants in zip(local_models, local_variants):
                            _activate(model, variants, condition["parameters"])
                        models = [global_model, high_model, *local_models]
                        identities = [parameter_hash(m) if m is not None else None for m in models]
                        methods = []
                        for controller in ("global", "regional"):
                            for method in protocol["high_methods"]:
                                path = bank_dir / f"{condition['name']}_{controller}_{method}.jsonl.gz"
                                methods.append(_evaluate_file(path, graph, interface, global_model, local_models, high_model,
                                    tasks, distances, controller, method, condition, protocol))
                        if identities != [parameter_hash(m) if m is not None else None for m in models]:
                            raise RuntimeError("Regional evaluation mutated model weights")
                        manifest["blocks"].append({"graph_index": graph_index, "seed": seed, "partition": spec["name"],
                            "condition": condition, "methods": methods, "stats": stats,
                            "directory": str(bank_dir.resolve()), "interface_sha256": sha256_file(part_dir / "interface.json"),
                            "model_file_hashes": model_hashes, "effective_parameter_hashes": identities})
                        atomic_write_json(output / "manifest.json", manifest)
                        print(json.dumps({"graph": graph_index, "seed": seed, "partition": spec["name"],
                            "condition": condition["name"], "success": {m['controller']+'/'+m['high_method']:f"{m['counts']['successes']}/{m['counts']['tasks']}" for m in methods}}), flush=True)
        if sha256_file(reference_path) != manifest["reference_sha256"]:
            raise RuntimeError("Algorithm reference changed")
        manifest.update(status="completed", finished_at=datetime.now(timezone.utc).isoformat(), elapsed_seconds=perf_counter()-started,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        atomic_write_json(output / "manifest.json", manifest)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter()-started)
        atomic_write_json(output / "manifest.json", manifest)
        raise
    print(f"Partitioned CML complete: {output.resolve()}", flush=True)
    return 0


def evaluate_saved(protocol, source, output=None):
    """Change inference controls while retaining the exact trained model bank."""
    source = Path(source).resolve()
    parent = json.loads((source/"manifest.json").read_text())
    previous = json.loads((source/"protocol.json").read_text())
    if parent["status"] != "completed":
        raise ValueError("Regional reuse requires a completed source run")
    invariant = ("graphs", "partitions", "dimension", "high_dimension", "epochs", "seeds",
                 "task_seed", "partition_seed", "query_bins", "queries_per_bin", "visits_per_edge",
                 "high_visits_per_edge", "algorithm_reference")
    if any(protocol[k] != previous[k] for k in invariant):
        raise ValueError("Regional reuse cannot change graph, partition, model or cohort identity")
    device = torch.device(protocol["device"])
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA is unavailable")
        torch.cuda.set_per_process_memory_fraction(protocol.get("gpu_memory_fraction", .1), device)
    output = output or Path("outputs/partitioned_cml") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output/"protocol.json", protocol)
    archive_package_sources(output/"source")
    hashes = {str(source/name): sha256_file(source/name) for name in ("manifest.json", "protocol.json")}
    manifest = {"status": "running", "scope": protocol["scope"], "source_run": str(source),
        "graphs": parent["graphs"], "flat_blocks": [], "blocks": [], "reused_input_hashes": hashes,
        "device": str(device), "torch": torch.__version__, "numpy": np.__version__,
        "started_at": datetime.now(timezone.utc).isoformat(), "training_updates_added": 0,
        "calibration_seconds_this_run": 0.}
    atomic_write_json(output/"manifest.json", manifest)
    print(f"Regional frozen controls: {output.resolve()}", flush=True)
    started = perf_counter()
    def load(path):
        path = Path(path).resolve()
        hashes[str(path)] = sha256_file(path)
        return GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(path), device=device)
    bank_index = {}
    for row in parent["blocks"]:
        key = row["graph_index"], row["seed"], row["partition"]
        if key in bank_index and bank_index[key]["model_file_hashes"] != row["model_file_hashes"]:
            raise ValueError("Ambiguous model bank identity")
        bank_index[key] = row
    try:
        for parent_graph in parent["graphs"]:
            index, directory = parent_graph["graph_index"], Path(parent_graph["directory"])
            data = json.loads((directory/"graph.json").read_text())
            if sha256_file(directory/"graph.json") != parent_graph["graph_sha256"] or sha256_file(directory/"tasks.json") != parent_graph["tasks_sha256"]:
                raise ValueError("Source graph or task cohort changed")
            graph = BenchmarkGraph(data["n_states"], tuple(map(tuple, data["edges"])), data["family"], data["metadata"])
            tasks = [tuple(pair) for pair in json.loads((directory/"tasks.json").read_text())["tasks"]]
            distances = shortest_step_distances(graph)
            flat_interface = build_portal_interface(graph, {"regions": [list(range(graph.n_states))]})
            for seed in protocol["seeds"]:
                target = output/f"graph_{index:03d}"/f"seed_{seed}"
                target.mkdir(parents=True)
                global_model = load(directory/f"seed_{seed}"/"global_model.pt")
                global_variants = _variants(global_model)
                manifest["calibration_seconds_this_run"] += global_variants["calibration_seconds"]
                for condition in protocol["conditions"]:
                    _activate(global_model, global_variants, condition.get("low_parameters", condition["parameters"]))
                    identity = parameter_hash(global_model)
                    methods = [_evaluate_file(target/f"{condition['name']}_{method}.jsonl.gz", graph, flat_interface,
                        global_model, [], None, tasks, distances, "global", method, condition, protocol)
                        for method in protocol["flat_methods"]]
                    if parameter_hash(global_model) != identity:
                        raise RuntimeError("Frozen global weights changed")
                    manifest["flat_blocks"].append({"graph_index": index, "seed": seed, "condition": condition,
                        "global_parameter_hash": identity, "global_parameters": _parameters(global_model),
                        "methods": methods, "training_added_this_run": 0})
                for spec in protocol["partitions"]:
                    key = index, seed, spec["name"]
                    if key not in bank_index:
                        continue
                    old = bank_index[key]
                    bank = Path(old["directory"])
                    for path, digest in old["model_file_hashes"].items():
                        if sha256_file(Path(path)) != digest:
                            raise ValueError("A reused model file changed")
                        hashes[path] = digest
                    if sha256_file(bank.parent/"interface.json") != old["interface_sha256"]:
                        raise ValueError("Reused interface changed")
                    interface = json.loads((bank.parent/"interface.json").read_text())
                    hashes[str(bank.parent/"interface.json")] = old["interface_sha256"]
                    local = [load(bank/f"region_{r:03d}.pt") if row["edges"] else None for r, row in enumerate(interface["regions"])]
                    high = load(bank/"high_model.pt") if interface["edges"] else None
                    local_variants, high_variants = list(map(_variants, local)), _variants(high)
                    manifest["calibration_seconds_this_run"] += sum(v["calibration_seconds"] for v in local_variants if v is not None)
                    if high_variants is not None:
                        manifest["calibration_seconds_this_run"] += high_variants["calibration_seconds"]
                    destination = output/f"graph_{index:03d}"/spec["name"]/f"seed_{seed}"
                    destination.mkdir(parents=True)
                    for condition in protocol["conditions"]:
                        low_mode = condition.get("low_parameters", condition["parameters"])
                        high_mode = condition.get("high_parameters", condition["parameters"])
                        _activate(global_model, global_variants, low_mode)
                        _activate(high, high_variants, high_mode)
                        for model, variants in zip(local, local_variants):
                            _activate(model, variants, low_mode)
                        models = [global_model, high, *local]
                        identities = [parameter_hash(m) if m is not None else None for m in models]
                        methods = [_evaluate_file(destination/f"{condition['name']}_{controller}_{method}.jsonl.gz",
                            graph, interface, global_model, local, high, tasks, distances, controller, method, condition, protocol)
                            for controller in ("global", "regional") for method in protocol["high_methods"]]
                        if identities != [parameter_hash(m) if m is not None else None for m in models]:
                            raise RuntimeError("Reevaluation mutated model parameters")
                        manifest["blocks"].append({"graph_index": index, "seed": seed, "partition": spec["name"],
                            "condition": condition, "methods": methods, "stats": old["stats"],
                            "directory": str(bank), "execution_directory": str(destination.resolve()),
                            "interface_sha256": old["interface_sha256"], "model_file_hashes": old["model_file_hashes"],
                            "effective_parameter_hashes": identities, "training_added_this_run": 0})
                        atomic_write_json(output/"manifest.json", manifest)
                        print(json.dumps({"graph": index, "seed": seed, "partition": spec["name"], "condition": condition["name"],
                            "success": {m['controller']+'/'+m['high_method']:f"{m['counts']['successes']}/{m['counts']['tasks']}" for m in methods}}), flush=True)
        if any(sha256_file(Path(p)) != digest for p, digest in hashes.items()):
            raise RuntimeError("A reused input changed during regional controls")
        manifest.update(status="completed", elapsed_seconds=perf_counter()-started,
            finished_at=datetime.now(timezone.utc).isoformat(),
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
        atomic_write_json(output/"manifest.json", manifest)
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter()-started)
        atomic_write_json(output/"manifest.json", manifest)
        raise
    print(f"Regional frozen controls complete: {output.resolve()}", flush=True)
    return 0
