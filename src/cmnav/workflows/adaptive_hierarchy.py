"""Train, propose, validate and test failure-guided regional CML structures."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
from time import perf_counter
import traceback
import uuid

import numpy as np
import torch

from cmnav.data.graph_partitions import build_portal_interface, partition_graph, regional_replay, audit_portal_interface
from cmnav.data.graph_walks import balanced_edge_walks
from cmnav.data.study_graphs import load_study_graph, make_query_splits
from cmnav.evaluation.partitioned_cml import evaluate_partitioned_task
from cmnav.methods.adaptive_regions import failure_guided_split, selection_score
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.methods.nonnegative_inverse import NonnegativeDisplacementInverse
from cmnav.planning.graph_routes import dijkstra_route
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import tensor_state, load_checkpoint
from cmnav.runtime.source_snapshot import archive_package_sources


def model_parameters(model):
    return sum(getattr(model, name).numel() for name in ("Q", "V", "W", "G")) if model else 0


def raw_tensors(model):
    return {name: getattr(model, name).clone() for name in ("Q", "V", "W", "G")} if model else None


def calibrate_model(model):
    if model is None:
        return None
    started = perf_counter()
    encoding = model.Q.detach().cpu().numpy().astype(np.float64)
    differences = np.stack([encoding[:, target] - encoding[:, source] for source, target in model.edges], axis=1)
    labels = np.zeros((model.n_edges, model.n_states))
    for action, (source, _) in enumerate(model.edges):
        labels[action, source] = 1.
    fitted = {"Q": encoding, "V": differences, "W": np.linalg.pinv(differences, rcond=1e-10),
              "G": labels @ np.linalg.pinv(encoding, rcond=1e-10)}
    return {"tensors": {name: torch.as_tensor(value, dtype=torch.float32, device=model.device)
                         for name, value in fitted.items()}, "seconds": perf_counter() - started,
            "information": "all_observed_transitions_and_available_action_labels;no_goal_route_labels"}


def activate(model, tensors):
    if model is not None:
        for name, value in tensors.items():
            setattr(model, name, value)


class HierarchyStudy:
    def __init__(self, protocol, directory):
        self.protocol, self.directory = protocol, directory
        self.device = torch.device(protocol["device"])
        self.reference = json.loads(Path(protocol["algorithm_reference"]).read_text())
        self.started = perf_counter()
        self.training_seconds = 0.
        self.summary = {"schema": "cmnav.adaptive_hierarchy_run.v1", "status": "running", "blocks": [],
                        "selection_events": [], "training_seconds": 0., "protocol": protocol,
                        "torch_version": torch.__version__, "device": str(self.device)}

    def persist(self):
        self.summary.update(elapsed_seconds=perf_counter() - self.started, training_seconds=self.training_seconds)
        atomic_write_json(self.directory / "summary.json", self.summary)

    def new_model(self, states, edges, dimension, seed, rate=None):
        return GenerativeCognitiveMapLearner(states, edges, dimension=dimension, seed=seed,
            device=self.device, reference_metadata=self.reference,
            inverse_learning_rate=rate or self.protocol["inverse_learning_rates"][0])

    def fit(self, model, trajectories, epochs, directory, label):
        directory.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        def progress(row):
            if row["epoch"] % 5 == 0:
                print(json.dumps({"training": label, "epoch": row["epoch"],
                                  "prediction_mse": row["prediction_mse"]}), flush=True)
            if perf_counter() - self.started > self.protocol["max_seconds"]:
                raise TimeoutError("Registered study time budget reached")
        result = model.fit(trajectories, epochs=epochs, progress_callback=progress)
        self.training_seconds += perf_counter() - started
        atomic_write_json(directory / (label + "_training.json"), result)
        torch.save(tensor_state(model), directory / (label + ".pt"))
        return result

    def make_bank(self, graph, partition, replay, global_model, seed, directory, *, parent=None, initial=None, epochs=None):
        directory.mkdir(parents=True, exist_ok=True)
        interface = build_portal_interface(graph, partition, macro_mode="shortest_segments")
        atomic_write_json(directory / "partition.json", partition)
        atomic_write_json(directory / "interface.json", interface)
        local_replay = regional_replay(replay, interface)
        atomic_write_json(directory / "regional_replay.json", local_replay)
        models, reports = [], []
        for region_id, region in enumerate(interface["regions"]):
            if not region["edges"]:
                models.append(None)
                continue
            model = self.new_model(len(region["nodes"]), region["edges"], global_model.dimension, seed + 101 * region_id)
            if parent is not None:
                source_id = parent["interface"]["owner"][region["nodes"][0]]
                source_record = parent["interface"]["regions"][source_id]
                source_model = parent["models"][source_id]
                state_ids = [source_record["nodes"].index(node) for node in region["nodes"]]
                action_ids = [source_record["global_actions"].index(action) for action in region["global_actions"]]
                tensors = raw_tensors(source_model)
            else:
                state_ids, action_ids = region["nodes"], region["global_actions"]
                tensors = initial
            if tensors is not None:
                model.Q = tensors["Q"][:, state_ids].clone()
                model.V = tensors["V"][:, action_ids].clone()
                model.W = tensors["W"][action_ids].clone()
                model.G = tensors["G"][action_ids].clone()
            reports.append(self.fit(model, local_replay[region_id], epochs or self.protocol["epochs"], directory,
                                    f"region_{region_id:03d}"))
            models.append(model)
        high = None
        if interface["edges"]:
            high = self.new_model(len(interface["port_nodes"]), interface["edges"], self.protocol["high_dimension"], seed + 50003)
            high_replay = balanced_edge_walks(high.n_states, high.edges, visits_per_edge=self.protocol["visits_per_edge"], seed=seed + 50003)
            atomic_write_json(directory / "high_replay.json", high_replay)
            reports.append(self.fit(high, [row["transitions"] for row in high_replay["trajectories"]],
                                    self.protocol["high_epochs"], directory, "high"))
        bank = {"partition": partition, "interface": interface, "models": models, "high": high,
                "directory": directory, "raw": [raw_tensors(model) for model in [*models, high]],
                "calibrated": None, "parameters": sum(map(model_parameters, [*models, high])),
                "training_transitions": sum(row["updates_added"] for row in reports),
                "training_batches": sum(row["trajectory_updates_added"] for row in reports)}
        atomic_write_json(directory / "bank.json", {key: bank[key] for key in ("parameters", "training_transitions", "training_batches")})
        return bank

    def global_bank(self, graph, model, directory):
        partition = {"method": "single_global_region", "regions": [list(range(graph.n_states))]}
        interface = build_portal_interface(graph, partition)
        return {"partition": partition, "interface": interface, "models": [model], "high": None,
                "directory": directory, "raw": [raw_tensors(model), None], "calibrated": None,
                "parameters": model_parameters(model), "training_transitions": model.updates,
                "training_batches": model.trajectory_updates}

    def restore_bank(self, directory, graph):
        if (directory / "global.pt").exists():
            model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(directory / "global.pt"), device=self.device)
            return self.global_bank(graph, model, directory), model
        interface = json.loads((directory / "interface.json").read_text())
        models = [GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(directory / f"region_{index:03d}.pt"), device=self.device)
                  if record["edges"] else None for index, record in enumerate(interface["regions"])]
        high = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(directory / "high.pt"), device=self.device) if (directory / "high.pt").exists() else None
        return {"partition": json.loads((directory / "partition.json").read_text()), "interface": interface,
                "models": models, "high": high, "directory": directory,
                "raw": [raw_tensors(model) for model in [*models, high]], "calibrated": None,
                "parameters": sum(map(model_parameters, [*models, high]))}, None

    def evaluate(self, graph, bank, global_model, tasks, distances, *, split, method, condition="raw"):
        models = [*bank["models"], bank["high"]]
        if condition == "calibrated" and bank["calibrated"] is None:
            bank["calibrated"] = [calibrate_model(model) for model in models]
            atomic_write_json(bank["directory"] / "calibration.json", {
                "seconds": sum(row["seconds"] for row in bank["calibrated"] if row),
                "scope": "all_observed_Q_V_W_G;additional_solve_cost"})
        for index, model in enumerate(models):
            if model is not None:
                activate(model, bank["raw"][index] if condition == "raw" else bank["calibrated"][index]["tensors"])
        settings = {"reference": "current", "max_graph_steps": 4 * graph.n_states,
                    "max_model_decisions": 16 * graph.n_states, "gcml_candidates": 4,
                    "noise_scale": .2, "association_radius": .1, "attachment_mode": "reachable_nearest"}
        rows = []
        flat = len(bank["partition"]["regions"]) == 1
        effective_method = "flat_" + method if flat and method in {"cml", "gcml_zero", "gcml_sample"} else method
        effective_global = bank["models"][0] if flat else global_model
        path = bank["directory"] / f"{split}_{method}_{condition}.jsonl.gz"
        with gzip.open(path, "xt", encoding="utf-8") as stream:
            for index, (start, goal) in enumerate(tasks):
                if flat and method == "dijkstra":
                    started = perf_counter()
                    route = dijkstra_route(graph.n_states, graph.edges, [1.] * len(graph.edges), start, goal)
                    actions = route["actions"]
                    result = {"start": start, "goal": goal, "success": actions is not None,
                              "status": "goal_reached" if actions is not None else "unreachable",
                              "nodes": [start] + [graph.edges[action][1] for action in (actions or [])],
                              "actions": actions, "queries": [], "graph_steps": len(actions or []),
                              "counts": {"dense_readout_macs": 0, "graph_expansions": route["expansions"]},
                              "elapsed_seconds": perf_counter() - started,
                              "information": "explicit_fine_graph_dijkstra_reference"}
                else:
                    result = evaluate_partitioned_task(graph, bank["interface"], effective_global, bank["models"], bank["high"],
                        start=start, goal=goal, controller="regional", high_method=effective_method, config=settings,
                        seed=self.protocol["task_seed"] + index)
                result["shortest_steps_audit_only"] = int(distances[start, goal])
                result["split"] = split
                stream.write(json.dumps(result, allow_nan=False) + "\n")
                rows.append(result)
        for model, original in zip(models, bank["raw"]):
            activate(model, original)
        block = {"bank": str(bank["directory"]), "split": split, "method": method, "condition": condition,
                 "tasks": len(rows), "successes": sum(row["success"] for row in rows),
                 "statuses": dict(Counter(row["status"] for row in rows)), "parameters": bank["parameters"],
                 "total_graph_steps": sum(row["graph_steps"] for row in rows),
                 "dense_readout_macs": sum(row["counts"]["dense_readout_macs"] for row in rows),
                 "elapsed_seconds": sum(row["elapsed_seconds"] for row in rows),
                 "file": str(path), "sha256": sha256_file(path)}
        self.summary["blocks"].append(block)
        self.persist()
        print(json.dumps({key: block[key] for key in ("bank", "split", "method", "condition", "successes", "tasks")}), flush=True)
        return rows

    def flow_reference(self, graph, model, queries, directory):
        directory.mkdir(parents=True, exist_ok=True)
        encoding = model.Q.detach().cpu().numpy().astype(np.float64)
        forward = np.stack([encoding[:, target] - encoding[:, source] for source, target in graph.edges], axis=1)
        solver = NonnegativeDisplacementInverse(forward)
        outgoing = graph.outgoing()
        rows = []
        flows = []
        for start, goal in queries:
            result = solver.solve(encoding[:, goal] - encoding[:, start], tolerance=1e-7,
                                  max_iterations=self.protocol["flow_iterations"])
            flow = result.pop("flow")
            result.pop("dual_state")
            flows.append(flow)
            node, nodes, actions = start, [start], []
            status = result["status"]
            if result["converged"]:
                for _ in range(graph.n_states):
                    if node == goal:
                        status = "goal_reached"
                        break
                    legal = [action for action in outgoing[node] if flow[action] > 1e-6]
                    if not legal:
                        status = "empty_positive_support"
                        break
                    action = max(legal, key=lambda item: (flow[item], -item))
                    actions.append(action)
                    node = graph.edges[action][1]
                    if node in nodes:
                        status = "positive_support_cycle"
                        break
                    nodes.append(node)
            rows.append({"start": start, "goal": goal, "success": node == goal,
                         "status": status, "nodes": nodes, "actions": actions, "solver": result})
        np.savez_compressed(directory / "flows.npz", flows=np.stack(flows))
        atomic_write_json(directory / "results.json", {"tasks": rows, "setup_seconds": solver.setup_seconds,
            "information": "explicit_observed_forward_calibration_and_per_query_global_convex_solve;actual_current_actions",
            "gcml_imagination_used": False, "successes": sum(row["success"] for row in rows)})

    def graph_run(self, spec, graph_index):
        graph, conversion = load_study_graph(spec["path"], spec["scene_id"])
        graph_dir = self.directory / f"graph_{graph_index:03d}"
        graph_dir.mkdir()
        excluded = []
        for source in spec.get("exclude_queries", []):
            value = json.loads(Path(source).read_text())
            excluded.extend(value if isinstance(value, list) else value["historical"] + value["new_stratified"])
        splits, distances = make_query_splits(graph, seed=self.protocol["task_seed"] + graph_index,
                                             counts=self.protocol["query_counts"], excluded=excluded)
        atomic_write_json(graph_dir / "graph.json", graph.to_dict())
        atomic_write_json(graph_dir / "conversion.json", conversion)
        atomic_write_json(graph_dir / "queries.json", {"splits": splits, "excluded_pairs": excluded,
            "selection": "disjoint_reachable_pair_strata_on_known_graph;not_unseen_scene"})
        print(json.dumps({"graph": graph_index, "states": graph.n_states, "edges": len(graph.edges)}), flush=True)
        for seed in self.protocol["seeds"]:
            seed_dir = graph_dir / f"seed_{seed}"
            seed_dir.mkdir()
            replay = balanced_edge_walks(graph.n_states, graph.edges, visits_per_edge=self.protocol["visits_per_edge"],
                                         seed=self.protocol["replay_seed"] + graph_index)
            trajectories = [row["transitions"] for row in replay["trajectories"]]
            atomic_write_json(seed_dir / "replay.json", replay)
            global_model = self.new_model(graph.n_states, graph.edges, self.protocol["dimension"], seed)
            initial = raw_tensors(global_model)
            flat_dir = seed_dir / "flat_initial"
            self.fit(global_model, trajectories, self.protocol["warmup_epochs"], flat_dir, "global")
            current = self.global_bank(graph, global_model, flat_dir)
            banks = [("flat_initial", current)]
            train_rows = self.evaluate(graph, current, global_model, splits["train"], distances, split="train", method="cml")
            dev_rows = self.evaluate(graph, current, global_model, splits["development"], distances, split="development", method="cml")
            current_score = selection_score(dev_rows, parameters=current["parameters"], baseline_parameters=model_parameters(global_model),
                portals=0, states=graph.n_states, penalty=self.protocol["complexity_penalty"])
            last_candidate = None
            attempted_rounds = 0
            for round_index in range(self.protocol["rounds"]):
                partition, proposal = failure_guided_split(graph, current["partition"], current["models"], train_rows,
                                                          minimum_size=self.protocol["minimum_region_size"])
                if partition is None:
                    self.summary["selection_events"].append({"graph": graph_index, "seed": seed, "round": round_index,
                                                              "proposal": proposal, "accepted": False})
                    break
                candidate = self.make_bank(graph, partition, replay, global_model, seed,
                    seed_dir / f"adaptive_round_{round_index:02d}", parent=current)
                attempted_rounds += 1
                last_candidate = candidate
                candidate_dev = self.evaluate(graph, candidate, global_model, splits["development"], distances,
                                              split="development", method="cml")
                score = selection_score(candidate_dev, parameters=candidate["parameters"], baseline_parameters=model_parameters(global_model),
                    portals=len(candidate["interface"]["port_nodes"]), states=graph.n_states, penalty=self.protocol["complexity_penalty"])
                accepted = score["score"] > current_score["score"] + 1e-9
                event = {"graph": graph_index, "seed": seed, "round": round_index, "proposal": proposal,
                         "previous_score": current_score, "candidate_score": score, "accepted": accepted,
                         "candidate_bank": str(candidate["directory"])}
                self.summary["selection_events"].append(event)
                atomic_write_json(candidate["directory"] / "selection.json", event)
                banks.append((f"adaptive_round_{round_index:02d}", candidate))
                if accepted:
                    current, current_score = candidate, score
                    train_rows = self.evaluate(graph, current, global_model, splits["train"], distances,
                                               split="train", method="cml")
                else:
                    break
                self.persist()
            atomic_write_json(seed_dir / "selected_structure.json", {"bank": str(current["directory"]),
                "partition": current["partition"], "score": current_score, "uses_test_results": False})
            if last_candidate is not None:
                scratch = self.make_bank(graph, last_candidate["partition"], replay, global_model, seed,
                                         seed_dir / "learned_partition_from_initial", initial=initial,
                                         epochs=self.protocol["warmup_epochs"] + attempted_rounds * self.protocol["epochs"])
                banks.append(("learned_partition_from_initial", scratch))
            for method in ("balanced_bfs", "spectral_connected"):
                partition = partition_graph(graph, method, self.protocol["fixed_max_nodes"], self.protocol["partition_seed"])
                bank = self.make_bank(graph, partition, replay, global_model, seed, seed_dir / method, initial=initial,
                                      epochs=self.protocol["warmup_epochs"] + self.protocol["rounds"] * self.protocol["epochs"])
                banks.append((method, bank))
            target_bank = current if last_candidate is None else last_candidate
            matched_dimension = max(8, round(target_bank["parameters"] / (graph.n_states + 3 * len(graph.edges))))
            dimension_options = sorted({self.protocol["dimension"], self.protocol["wide_dimension"], matched_dimension})
            for dimension in dimension_options:
                candidates = []
                for rate_index, rate in enumerate(self.protocol["inverse_learning_rates"]):
                    model = self.new_model(graph.n_states, graph.edges, dimension, seed, rate)
                    directory = seed_dir / f"flat_d{dimension}_rate{rate_index}"
                    self.fit(model, trajectories, self.protocol["warmup_epochs"] + self.protocol["rounds"] * self.protocol["epochs"], directory, "global")
                    bank = self.global_bank(graph, model, directory)
                    rows = self.evaluate(graph, bank, model, splits["development"], distances, split="development", method="cml")
                    candidates.append((sum(row["success"] for row in rows), -rate_index, bank, model))
                _, _, chosen, chosen_model = max(candidates, key=lambda row: row[:2])
                for condition in ("raw", "calibrated"):
                    self.evaluate(graph, chosen, chosen_model, splits["test"], distances,
                                  split="test", method="cml", condition=condition)
                atomic_write_json(seed_dir / f"flat_d{dimension}_selection.json", {
                    "chosen": str(chosen["directory"]), "development_successes": [row[0] for row in candidates],
                    "dimension": dimension, "matched_to_parameters": target_bank["parameters"],
                    "matched_dimension": matched_dimension})
            for name, bank in banks:
                audit = audit_portal_interface(graph, bank["interface"])
                atomic_write_json(bank["directory"] / "interface_audit.json", audit)
                if audit["portal_spurious_pairs"] or audit["portal_lost_pairs"]:
                    raise RuntimeError("Learned regional structure does not preserve directed reachability")
                for condition in ("raw", "calibrated"):
                    for method in ("cml", "dijkstra", "gcml_zero"):
                        self.evaluate(graph, bank, global_model, splits["test"], distances,
                                      split="test", method=method, condition=condition)
            self.flow_reference(graph, global_model, splits["test"][:self.protocol["flow_queries"]], seed_dir / "flow_reference")
            self.persist()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.adaptive_hierarchy_protocol.v1":
        raise ValueError("Unsupported adaptive hierarchy protocol")
    torch.set_num_threads(1)
    if protocol["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Registered GPU is unavailable")
    directory = args.output or Path("outputs/adaptive_hierarchy") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write_json(directory / "protocol.json", protocol)
    archive_package_sources(directory / "source")
    study = HierarchyStudy(protocol, directory)
    print(f"Adaptive hierarchy study: {directory.resolve()}", flush=True)
    try:
        for index, spec in enumerate(protocol["graphs"]):
            study.graph_run(spec, index)
        study.summary["status"] = "completed"
    except BaseException as error:
        study.summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        study.persist()
    return 0


def controls_main(argv=None):
    parser = argparse.ArgumentParser(description="Post-hoc structure controls on fresh, disjoint queries")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    source = args.source_run.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    study = HierarchyStudy(protocol, args.output)
    study.summary["scope"] = "post_hoc_same_region_count_controls;fresh_queries_exclude_all_primary_splits"

    try:
        for graph_index, spec in enumerate(protocol["graphs"]):
            graph, _ = load_study_graph(spec["path"], spec["scene_id"])
            graph_source = source / f"graph_{graph_index:03d}"
            previous_queries = json.loads((graph_source / "queries.json").read_text())
            excluded = previous_queries["excluded_pairs"] + [pair for rows in previous_queries["splits"].values() for pair in rows]
            queries, distances = make_query_splits(graph, seed=protocol["control_task_seed"] + graph_index,
                                                   counts={"test": protocol["control_queries"]}, excluded=excluded)
            graph_output = args.output / f"graph_{graph_index:03d}"
            graph_output.mkdir()
            atomic_write_json(graph_output / "queries.json", {"splits": queries, "excluded_pairs": excluded})
            for seed in protocol["seeds"]:
                seed_source = graph_source / f"seed_{seed}"
                seed_output = graph_output / f"seed_{seed}"
                seed_output.mkdir()
                original = study.new_model(graph.n_states, graph.edges, protocol["dimension"], seed)
                initial = raw_tensors(original)
                global_bank, global_model = study.restore_bank(seed_source / "flat_initial", graph)
                replay = json.loads((seed_source / "replay.json").read_text())
                proposed_directories = sorted(seed_source.glob("adaptive_round_*"))
                learned_source = proposed_directories[-1] if proposed_directories else seed_source / "flat_initial"
                learned_bank, _ = study.restore_bank(learned_source, graph)
                target_regions = len(learned_bank["partition"]["regions"])
                epochs = protocol["warmup_epochs"] + len(proposed_directories) * protocol["epochs"]
                banks = []
                for condition in ("topology_only", "representation_only_static"):
                    partition = {"method": condition, "regions": [list(range(graph.n_states))]}
                    proposals = []
                    for _ in range(target_regions - 1):
                        interface = build_portal_interface(graph, partition, macro_mode="shortest_segments")
                        proposal_models = []
                        for region in interface["regions"]:
                            if not region["edges"]:
                                proposal_models.append(None)
                                continue
                            model = study.new_model(len(region["nodes"]), region["edges"], global_model.dimension, seed)
                            if condition == "topology_only":
                                model.Q.zero_()
                                model.V.zero_()
                            else:
                                model.Q = global_model.Q[:, region["nodes"]].clone()
                                model.V = global_model.V[:, region["global_actions"]].clone()
                            proposal_models.append(model)
                        proposed, evidence = failure_guided_split(graph, partition, proposal_models, [], minimum_size=protocol["minimum_region_size"])
                        if proposed is None:
                            raise RuntimeError("Could not construct the registered region-count control")
                        partition = proposed
                        partition["method"] = condition
                        proposals.append(evidence)
                    bank = study.make_bank(graph, partition, replay, global_model, seed, seed_output / condition,
                                           initial=initial, epochs=epochs)
                    atomic_write_json(bank["directory"] / "proposal_history.json", {"target_regions": target_regions,
                        "proposals": proposals, "selection_uses_training_failures": False,
                        "uses_learned_representation": condition != "topology_only"})
                    banks.append((condition, bank, global_model))
                reuse = [learned_source, seed_source / "learned_partition_from_initial", seed_source / "balanced_bfs",
                         seed_source / "spectral_connected", seed_source / "flat_initial"]
                for dimension in (protocol["dimension"], protocol["wide_dimension"]):
                    selection = json.loads((seed_source / f"flat_d{dimension}_selection.json").read_text())
                    reuse.append(Path(selection["chosen"]).resolve())
                seen = set()
                for directory in reuse:
                    if directory.resolve() in seen:
                        continue
                    seen.add(directory.resolve())
                    bank, replacement_global = study.restore_bank(directory, graph)
                    output = seed_output / ("reused_" + directory.name)
                    output.mkdir()
                    atomic_write_json(output / "source_bank.json", {"path": str(directory.resolve()), "training_added": 0,
                        "weights": {path.name: sha256_file(path) for path in directory.glob("*.pt")}})
                    bank["directory"] = output
                    banks.append((directory.name, bank, replacement_global or global_model))
                for name, bank, evaluation_global in banks:
                    for condition in ("raw", "calibrated"):
                        study.evaluate(graph, bank, evaluation_global, queries["test"], distances,
                                       split="fresh_test", method="cml", condition=condition)
                    if not name.startswith("flat_"):
                        study.evaluate(graph, bank, evaluation_global, queries["test"], distances,
                                       split="fresh_test", method="dijkstra", condition="raw")
        study.summary["status"] = "completed"
    except BaseException as error:
        study.summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        study.persist()
    return 0


def continuation_main(argv=None):
    parser = argparse.ArgumentParser(description="Equal additional replay budget on frozen structures and capacity controls")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--previous-feedback", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    study = HierarchyStudy(protocol, args.output)
    study.summary["scope"] = "post_hoc_training_budget_confirmation;frozen_structures;new_explicit_query_cohort_on_known_graphs"
    try:
        for graph_index, spec in enumerate(protocol["graphs"]):
            graph, _ = load_study_graph(spec["path"], spec["scene_id"])
            previous = json.loads((args.previous_feedback / f"graph_{graph_index:03d}/queries.json").read_text())
            excluded = previous["excluded_pairs"] + previous["splits"]["test"]
            queries, distances = make_query_splits(graph, seed=2026120401 + graph_index, counts={"test": 48}, excluded=excluded)
            graph_dir = args.output / f"graph_{graph_index:03d}"
            graph_dir.mkdir()
            atomic_write_json(graph_dir / "queries.json", {"splits": queries, "excluded_pairs": excluded,
                "scope": "disjoint_from_previous_neural_query_cohorts;graph_and_other_ideal_diagnostics_already_known"})
            source_graph = args.source_run / f"graph_{graph_index:03d}"
            development = json.loads((source_graph / "queries.json").read_text())["splits"]["development"]
            for seed in protocol["seeds"]:
                source_seed = source_graph / f"seed_{seed}"
                seed_dir = graph_dir / f"seed_{seed}"
                seed_dir.mkdir()
                _, reference_global = study.restore_bank(source_seed / "flat_initial", graph)
                replay = json.loads((source_seed / "replay.json").read_text())
                arms = {name: source_seed / name for name in ("balanced_bfs", "spectral_connected", "learned_partition_from_initial")}
                arms["adaptive_proposal"] = sorted(source_seed.glob("adaptive_round_*"))[-1]
                for dimension in (1000, 2000):
                    selected = json.loads((source_seed / f"flat_d{dimension}_selection.json").read_text())
                    arms[f"flat_d{dimension}"] = Path(selected["chosen"])
                for name, source in arms.items():
                    arm_dir = seed_dir / name
                    arm_dir.mkdir()
                    bank, flat_model = study.restore_bank(source, graph)
                    global_model = flat_model or reference_global
                    local_replay = regional_replay(replay, bank["interface"])
                    high_replay = json.loads((source / "high_replay.json").read_text()) if bank["high"] else None
                    atomic_write_json(arm_dir / "source.json", {"path": str(source.resolve()),
                        "weights": {path.name: sha256_file(path) for path in source.glob("*.pt")},
                        "additional_visits_per_edge": 4 * protocol["continuation_epochs"][-1],
                        "unchanged_structure": True, "original_rate_selection_retained": True})
                    previous_epoch = 0
                    for target_epoch in protocol["continuation_epochs"]:
                        directory = arm_dir / f"extra_{target_epoch:04d}"
                        directory.mkdir()
                        bank["directory"] = directory
                        atomic_write_json(directory / "partition.json", bank["partition"])
                        atomic_write_json(directory / "interface.json", bank["interface"])
                        for region_id, model in enumerate(bank["models"]):
                            if model is not None:
                                study.fit(model, local_replay[region_id], target_epoch - previous_epoch, directory,
                                          "global" if flat_model else f"region_{region_id:03d}")
                        if bank["high"]:
                            study.fit(bank["high"], [row["transitions"] for row in high_replay["trajectories"]],
                                      target_epoch - previous_epoch, directory, "high")
                        bank["raw"] = [raw_tensors(model) for model in [*bank["models"], bank["high"]]]
                        bank["calibrated"] = None
                        study.evaluate(graph, bank, global_model, development, distances,
                                       split="development", method="cml", condition="raw")
                        previous_epoch = target_epoch
                    for condition in ("raw", "calibrated"):
                        study.evaluate(graph, bank, global_model, queries["test"], distances,
                                       split="budget_test", method="cml", condition=condition)
                    if bank["high"]:
                        for planner in ("dijkstra", "gcml_zero"):
                            study.evaluate(graph, bank, global_model, queries["test"], distances,
                                           split="budget_test", method=planner, condition="raw")
                    study.persist()
        study.summary["status"] = "completed"
    except BaseException as error:
        study.summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        study.persist()
    return 0


def paired_training_main(argv=None):
    parser = argparse.ArgumentParser(description="Before/after frozen-weight evaluation on one device and identical continuation queries")
    parser.add_argument("--continuation", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    continued = json.loads((args.continuation / "summary.json").read_text())
    if continued["status"] != "completed":
        raise ValueError("Paired comparison requires the registered continuation to finish")
    protocol = json.loads((args.continuation / "protocol.json").read_text())
    protocol["device"] = "cpu"
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    study = HierarchyStudy(protocol, args.output)
    study.summary["scope"] = "same_device_CPU_before_after;identical_fixed_queries;zero_additional_training"
    try:
        for graph_index, spec in enumerate(protocol["graphs"]):
            graph, _ = load_study_graph(spec["path"], spec["scene_id"])
            graph_name = f"graph_{graph_index:03d}"
            queries = json.loads((args.continuation / graph_name / "queries.json").read_text())["splits"]["test"]
            from cmnav.evaluation.goal_queries import shortest_step_distances
            distances = shortest_step_distances(graph)
            for seed in protocol["seeds"]:
                seed_name = f"seed_{seed}"
                _, reference_global = study.restore_bank(args.source_run / graph_name / seed_name / "flat_initial", graph)
                for arm in sorted((args.continuation / graph_name / seed_name).iterdir()):
                    if not arm.is_dir() or not (arm / "source.json").exists():
                        continue
                    original = Path(json.loads((arm / "source.json").read_text())["path"])
                    for phase, source in (("before", original), ("after", arm / f"extra_{protocol['continuation_epochs'][-1]:04d}")):
                        bank, flat = study.restore_bank(source, graph)
                        destination = args.output / graph_name / seed_name / arm.name / phase
                        destination.mkdir(parents=True)
                        bank["directory"] = destination
                        atomic_write_json(destination / "source.json", {"path": str(source.resolve()), "phase": phase,
                            "weights": {path.name: sha256_file(path) for path in source.glob("*.pt")}})
                        for condition in ("raw", "calibrated"):
                            study.evaluate(graph, bank, flat or reference_global, queries, distances,
                                           split="paired_budget_test", method="cml", condition=condition)
        study.summary["status"] = "completed"
    except BaseException as error:
        study.summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        study.persist()
    return 0


def flow_confirmation_main(argv=None):
    parser = argparse.ArgumentParser(description="Full-cohort calibrated nonnegative-flow reference after continued training")
    parser.add_argument("--continuation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if json.loads((args.continuation / "summary.json").read_text())["status"] != "completed":
        raise ValueError("Flow confirmation requires completed continuation")
    protocol = json.loads((args.continuation / "protocol.json").read_text())
    protocol["device"] = "cpu"
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    study = HierarchyStudy(protocol, args.output)
    rows = []
    for graph_index, spec in enumerate(protocol["graphs"]):
        graph, _ = load_study_graph(spec["path"], spec["scene_id"])
        queries = json.loads((args.continuation / f"graph_{graph_index:03d}/queries.json").read_text())["splits"]["test"]
        for seed in protocol["seeds"]:
            source = args.continuation / f"graph_{graph_index:03d}/seed_{seed}/flat_d1000/extra_{protocol['continuation_epochs'][-1]:04d}/global.pt"
            model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(source))
            if model.edges != graph.edges:
                raise ValueError("Flow checkpoint vocabulary differs from its graph")
            destination = args.output / f"graph_{graph_index:03d}/seed_{seed}"
            study.flow_reference(graph, model, queries, destination)
            result = json.loads((destination / "results.json").read_text())
            flows = np.load(destination / "flows.npz")["flows"]
            maximum_error = 0.
            incidence = graph.incidence()
            for index, task in enumerate(result["tasks"]):
                demand = np.zeros(graph.n_states)
                demand[task["start"]], demand[task["goal"]] = -1., 1.
                error = float(np.max(np.abs(incidence @ flows[index] - demand)))
                maximum_error = max(maximum_error, error)
                if task["success"]:
                    if any(graph.edges[action] != (task["nodes"][step], task["nodes"][step + 1])
                           or flows[index, action] <= 1e-6 for step, action in enumerate(task["actions"])):
                        raise AssertionError("Flow route does not follow its certified positive support")
            rows.append({"graph": graph_index, "seed": seed, "tasks": len(queries), "successes": result["successes"],
                         "source": str(source.resolve()), "source_sha256": sha256_file(source),
                         "setup_seconds": result["setup_seconds"], "solve_seconds": sum(task["solver"]["seconds"] for task in result["tasks"]),
                         "maximum_graph_conservation_error": maximum_error})
    atomic_write_json(args.output / "summary.json", {"status": "completed", "rows": rows, "training_added": 0,
        "scope": "all_continuation_queries;calibrated_Q-derived_forward;extra_global_optimization;observed_current_actions;not_native_GCML"})
    return 0
