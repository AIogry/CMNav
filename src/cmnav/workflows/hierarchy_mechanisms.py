"""Paired hierarchy controls reusing the existing landmark and GCML machinery."""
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
from cmnav.data.graph_benchmarks import BenchmarkGraph
from cmnav.data.landmark_hierarchy import build_landmark_hierarchy, balanced_macro_replay
from cmnav.evaluation.goal_queries import shortest_step_distances
from cmnav.evaluation.hierarchical_gcml import run_graph_task
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources
from cmnav.runtime.gcml_artifacts import parameter_hash


def _reused_file(directory: Path, name: str) -> Path:
    path = directory / name
    if path.is_file():
        return path.resolve()
    reference = json.loads((directory / "reused_inputs.json").read_text())[name]
    path = Path(reference["path"])
    if sha256_file(path) != reference["sha256"]:
        raise ValueError("Reused high artifact fingerprint changed")
    return path


def _reuse_index(protocol: dict, source_run: Path) -> tuple[dict, dict]:
    if not protocol.get("reuse_high_run"):
        return {}, {}
    root = Path(protocol["reuse_high_run"]).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    previous = json.loads((root / "protocol.json").read_text())
    if manifest.get("status") != "completed" or Path(manifest["source_run"]).resolve() != source_run:
        raise ValueError("High-level reuse requires a completed study over the same low-model run")
    if any(previous[key] != protocol[key] for key in ("high_epochs", "high_visits_per_edge")):
        raise ValueError("Reused high training does not match the declared schedule")
    result = {}
    for row in manifest["conditions"]:
        key = (row["graph_index"], row["dimension"], row["seed"], row["span"])
        if key in result and result[key]["directory"] != row["directory"]:
            raise ValueError("Ambiguous high-model reuse identity")
        result[key] = row
    return result, {str(manifest_path): sha256_file(manifest_path),
                    str(root / "protocol.json"): sha256_file(root / "protocol.json")}


@torch.no_grad()
def _control_parameters(model, mode: str) -> dict[str, torch.Tensor]:
    tensors = {name: getattr(model, name).clone() for name in ("Q", "V", "W", "G")}
    if mode == "raw":
        return tensors
    if mode not in {"G", "WVG"}:
        raise ValueError("Unknown parameter control")
    graph = BenchmarkGraph(model.n_states, model.edges, "learned_landmarks")
    labels = torch.zeros((model.n_edges, model.n_states), device=model.device)
    for action, (source, _) in enumerate(model.edges):
        labels[action, source] = 1.
    tensors["G"] = (labels.double() @ torch.linalg.pinv(model.Q.double(), rtol=1e-10)).float()
    if mode == "WVG":
        inverse, _ = inverse_geometry(graph, model.Q.cpu().numpy())
        tensors["W"] = torch.as_tensor(inverse, device=model.device, dtype=torch.float32)
        tensors["V"] = model.Q @ torch.as_tensor(graph.incidence(), device=model.device, dtype=torch.float32)
    return tensors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.hierarchy_mechanism_protocol.v1":
        raise ValueError("Unsupported hierarchy-mechanism protocol")
    source_run = args.source_run.resolve()
    parent = json.loads((source_run / "manifest.json").read_text())
    if parent.get("status") != "completed":
        raise ValueError("Parent training/intervention run must have completed")
    reuse, reused_hashes = _reuse_index(protocol, source_run)
    parameter_modes = sorted({condition["parameters"] for condition in protocol["conditions"]})
    device = torch.device(protocol["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA is unavailable")
    output = args.output or Path("outputs/hierarchy_mechanisms") / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / "protocol.json", protocol)
    archive_package_sources(output / "source")
    state = {"status": "running", "source_run": str(source_run),
             "source_manifest_sha256": sha256_file(source_run / "manifest.json"),
             "protocol_sha256": sha256_file(args.protocol),
             "reused_input_hashes": reused_hashes,
             "conditions": [], "started_at": datetime.now(timezone.utc).isoformat(),
             "torch": torch.__version__, "numpy": np.__version__, "device": str(device)}
    atomic_write_json(output / "manifest.json", state)
    print(f"Hierarchy mechanism study: {output.resolve()}", flush=True)
    started = perf_counter()
    try:
        for parent_record in parent["conditions"]:
            if parent_record["seed"] not in protocol["seeds"]:
                continue
            source = Path(parent_record["directory"])
            graph_data = json.loads((source / "graph.json").read_text())
            graph = BenchmarkGraph(graph_data["n_states"], tuple(map(tuple, graph_data["edges"])),
                                   graph_data["family"], graph_data["metadata"])
            low_state = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
            low_model = GenerativeCognitiveMapLearner.from_state_dict(low_state, device=device)
            if low_model.n_states != graph.n_states or low_model.edges != graph.edges:
                raise ValueError("Low checkpoint vocabulary differs from source graph")
            low_variants = {mode: _control_parameters(low_model, mode) for mode in parameter_modes}
            walks = json.loads((source / "walks.json").read_text())
            distances = shortest_step_distances(graph)
            pairs = [(int(s), int(g)) for s, g in zip(*np.where(distances > 0))]
            rng = np.random.default_rng(protocol["task_seed"] + parent_record["graph_index"])
            tasks = [pairs[int(i)] for i in rng.choice(len(pairs), min(protocol["tasks"], len(pairs)), replace=False)]
            task_source_sha = None
            if protocol.get("task_source") == "parent_native":
                task_source = source / "native_tasks.json"
                tasks = [tuple(pair) for pair in json.loads(task_source.read_text())["tasks"]]
                task_source_sha = sha256_file(task_source)
            if graph.family == "parallel_routes" and (0, 2) not in tasks:
                tasks = [(0, 2)] + tasks
            for span in protocol["landmark_spans"]:
                identity = f"graph_{parent_record['graph_index']:03d}_d{parent_record['dimension']}_seed{parent_record['seed']}_span{span}"
                directory = output / identity
                directory.mkdir()
                reuse_key = (parent_record["graph_index"], parent_record["dimension"], parent_record["seed"], span)
                reused_directory = None
                if protocol.get("reuse_high_run"):
                    if reuse_key not in reuse:
                        raise ValueError(f"Missing high-model reuse condition: {reuse_key}")
                    previous_row = reuse[reuse_key]
                    if (previous_row["source_model_sha256"] != sha256_file(source / "model.pt")
                            or previous_row["source_walks_sha256"] != sha256_file(source / "walks.json")):
                        raise ValueError("Reused hierarchy has different low model or replay")
                    reused_directory = Path(previous_row["directory"])
                    hierarchy_path = reused_directory / "hierarchy.json"
                    hierarchy = json.loads(hierarchy_path.read_text())
                    reused_hashes[str(hierarchy_path)] = sha256_file(hierarchy_path)
                    if (hierarchy["source_sha256"] != sha256_file(source / "walks.json")
                            or hierarchy["config"]["h_select"] != span
                            or hierarchy["config"]["macro_max_steps"] != 2 * span
                            or hierarchy["config"]["attach_max_steps"] != 2 * span):
                        raise ValueError("Reused hierarchy differs from requested construction")
                else:
                    hierarchy = build_landmark_hierarchy(
                        walks, n_states=graph.n_states, edges=list(graph.edges), source_sha256=sha256_file(source / "walks.json"),
                        h_select=span, formation_transitions=walks["emitted_transitions"],
                        macro_max_steps=2 * span, attach_max_steps=2 * span)
                atomic_write_json(directory / "hierarchy.json", hierarchy)
                atomic_write_json(directory / "tasks.json", {"tasks": tasks, "selection_seed": protocol["task_seed"],
                                  "source": protocol.get("task_source", "uniform_reachable"), "source_sha256": task_source_sha,
                                  "explicit_counterexample_included": graph.family == "parallel_routes"})
                high_model = None
                high_training = None
                if hierarchy["edges"]:
                    if reused_directory is not None:
                        references = {}
                        for filename in ("high_model.pt", "high_training.json", "high_replay.json"):
                            path = _reused_file(reused_directory, filename)
                            digest = sha256_file(path)
                            reused_hashes[str(path)] = digest
                            references[filename] = {"path": str(path), "sha256": digest}
                        atomic_write_json(directory / "reused_inputs.json", references)
                        high_state = torch.load(references["high_model.pt"]["path"], map_location="cpu", weights_only=True)
                        high_model = GenerativeCognitiveMapLearner.from_state_dict(high_state, device=device)
                        if (high_model.n_states != len(hierarchy["landmark_nodes"])
                                or high_model.edges != tuple(map(tuple, hierarchy["edges"]))
                                or high_model.dimension != low_model.dimension or high_model.seed != parent_record["seed"]
                                or high_model.epochs_completed != protocol["high_epochs"]):
                            raise ValueError("Reused high model does not match hierarchy or training settings")
                    else:
                        replay = balanced_macro_replay(hierarchy, visits_per_edge=protocol["high_visits_per_edge"],
                                                        seed=parent_record["seed"])
                        atomic_write_json(directory / "high_replay.json", replay)
                        high_model = GenerativeCognitiveMapLearner(
                            len(hierarchy["landmark_nodes"]), hierarchy["edges"], dimension=low_model.dimension,
                            seed=parent_record["seed"], reference_metadata=low_model.reference_metadata, device=device)
                        high_training = high_model.fit([row["transitions"] for row in replay["trajectories"]],
                                                       epochs=protocol["high_epochs"])
                        atomic_write_json(directory / "high_training.json", high_training)
                        torch.save(high_model.state_dict(), directory / "high_model.pt")
                high_variants = {mode: _control_parameters(high_model, mode) if high_model is not None else None
                                 for mode in parameter_modes}
                graph_pairs = set(map(tuple, hierarchy["edges"]))
                structure = {"landmarks": len(hierarchy["landmark_nodes"]), "macro_edges": len(graph_pairs),
                             "high_bidirected": all((t, s) in graph_pairs for s, t in graph_pairs),
                             "low_training_transitions": low_model.updates,
                             "additional_high_training_transitions": high_model.updates if high_model is not None else 0,
                             "high_training_added_this_run": high_model.updates if high_model is not None and reused_directory is None else 0,
                             "reused_high_directory": str(reused_directory) if reused_directory else None,
                             "low_parameter_count": sum(getattr(low_model, key).numel() for key in ("Q", "V", "W", "G")),
                             "additional_high_parameter_count": sum(getattr(high_model, key).numel() for key in ("Q", "V", "W", "G"))
                                 if high_model is not None else 0,
                             "structure_counters": hierarchy["counters"]}
                for condition in protocol["conditions"]:
                    for model, parameters in ((low_model, low_variants[condition["parameters"]]),
                                              (high_model, high_variants[condition["parameters"]])):
                        if model is not None:
                            for name, tensor in parameters.items():
                                setattr(model, name, tensor)
                    settings = {**protocol["planning"], "utility_reference": condition["reference"],
                                "noise_scale": condition["noise_scale"],
                                "search_goal_test": condition.get("search_goal_test", protocol["planning"].get("search_goal_test", "pop")),
                                "model_search_direct_policy": condition.get("model_search_direct_policy", protocol["planning"].get("model_search_direct_policy", "compete")),
                                "local_horizon": 2 * span, "flat_horizon": 2 * graph.n_states,
                                "high_horizon": max(1, 2 * len(hierarchy["landmark_nodes"])),
                                "max_model_transitions": condition.get("transition_budget_per_state", protocol["transition_budget_per_state"]) * graph.n_states,
                                "max_graph_steps": 4 * graph.n_states}
                    summaries = {}
                    frozen_hashes = {"low": parameter_hash(low_model),
                                     "high": parameter_hash(high_model) if high_model is not None else None}
                    for method in protocol["methods"]:
                        records = []
                        counts: Counter[str] = Counter()
                        method_start = perf_counter()
                        with gzip.open(directory / f"{condition['name']}_{method}.jsonl.gz", "xt", encoding="utf-8") as stream:
                            for task_index, (start, goal) in enumerate(tasks):
                                result = run_graph_task(
                                    method=method, low_model=low_model, high_model=high_model, hierarchy=hierarchy,
                                    start=start, goal=goal, low_edges=list(graph.edges), seed=protocol["planning_seed"] + task_index,
                                    config=settings)
                                result["shortest_steps"] = int(distances[start, goal])
                                result["path_stretch"] = result["graph_steps"] / result["shortest_steps"] if result["success"] else None
                                stream.write(json.dumps(result, allow_nan=False) + "\n")
                                counts["successes"] += int(result["success"])
                                counts["model_transitions"] += result["model_transitions"]
                                counts["graph_expansions"] += result["graph_expansions"]
                                counts["budget_blocked_queries"] += result["budget_blocked_queries"]
                                if not result["success"]:
                                    counts["failure_" + str(result["failure_phase"])] += 1
                                counts["completed_macros"] += result["completed_macros"]
                                counts["fallback_attempts"] += int(result["recovery"] is not None)
                                counts["fallback_successes"] += int(result["recovery"] is not None and result["success"])
                                counts["learned_search_expanded_states"] += result["planning_summary"]["search_expanded_states"]
                                for query in result["queries"]:
                                    counts[query["level"] + "_model_transitions"] += query.get("model_transitions", 0)
                                records.append({key: result[key] for key in (
                                    "start", "goal", "success", "reason", "failure_phase", "graph_steps", "path_stretch",
                                    "model_transitions", "graph_expansions", "budget_blocked_queries", "completed_macros")})
                        summaries[method] = {"tasks": len(tasks), "counts": dict(counts), "task_results": records,
                                             "success_rate": counts["successes"] / len(tasks),
                                             "elapsed_seconds": perf_counter() - method_start}
                    if parameter_hash(low_model) != frozen_hashes["low"] or (high_model is not None and parameter_hash(high_model) != frozen_hashes["high"]):
                        raise RuntimeError("Planning mutated a frozen model")
                    row = {"graph_index": parent_record["graph_index"], "graph_spec": parent_record["graph_spec"],
                           "n_states": graph.n_states, "low_edges": len(graph.edges),
                           "seed": parent_record["seed"], "dimension": parent_record["dimension"], "span": span, "condition": condition,
                           "structure": structure, "methods": summaries, "config": settings,
                           "parameter_hashes": frozen_hashes,
                           "source_model_sha256": sha256_file(source / "model.pt"),
                           "source_walks_sha256": sha256_file(source / "walks.json"), "directory": str(directory.resolve())}
                    state["conditions"].append(row)
                    atomic_write_json(output / "manifest.json", state)
                    print(json.dumps({"graph": parent_record["graph_index"], "seed": parent_record["seed"],
                                      "span": span, "condition": condition["name"],
                                      "success": {k: f"{v['counts']['successes']}/{v['tasks']}" for k, v in summaries.items()}}), flush=True)
        if any(sha256_file(Path(path)) != digest for path, digest in reused_hashes.items()):
            raise RuntimeError("A reused high-level input changed during evaluation")
        state.update(status="completed", elapsed_seconds=perf_counter() - started,
                     finished_at=datetime.now(timezone.utc).isoformat())
        atomic_write_json(output / "manifest.json", state)
    except BaseException as exc:
        state.update(status="failed", error=f"{type(exc).__name__}: {exc}", elapsed_seconds=perf_counter() - started)
        atomic_write_json(output / "manifest.json", state)
        raise
    print(f"Hierarchy mechanism results: {output.resolve()}")
    return 0
