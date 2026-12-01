"""Paired neural/flow/search planning with query-local execution feedback."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import torch

from cmnav.data.study_graphs import load_study_graph, make_query_splits
from cmnav.evaluation.interface_feedback import evaluate_interface_feedback
from cmnav.methods.gcml import GenerativeCognitiveMapLearner
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.gcml_artifacts import load_checkpoint, parameter_hash
from cmnav.runtime.source_snapshot import archive_package_sources


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--previous-controls", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "protocol.json", protocol)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    summary = {"schema": "cmnav.interface_feedback_run.v1", "status": "running", "blocks": [], "training_added": 0,
               "scope": "post_hoc_feedback_mechanism;third_disjoint_query_cohort;last_proposed_adaptive_bank_even_if_rejected"}
    started = perf_counter()
    for graph_index, spec in enumerate(protocol["graphs"]):
        graph, _ = load_study_graph(spec["path"], spec["scene_id"])
        previous = json.loads((args.previous_controls / f"graph_{graph_index:03d}/queries.json").read_text())
        excluded = previous["excluded_pairs"] + previous["splits"]["test"]
        splits, distances = make_query_splits(graph, seed=2026120301 + graph_index, counts={"test": 24}, excluded=excluded)
        graph_dir = args.output / f"graph_{graph_index:03d}"
        graph_dir.mkdir()
        atomic_write_json(graph_dir / "queries.json", {"splits": splits, "excluded_pairs": excluded})
        for seed in protocol["seeds"]:
            source = args.source_run / f"graph_{graph_index:03d}/seed_{seed}"
            bank = sorted(source.glob("adaptive_round_*"))[-1]
            interface = json.loads((bank / "interface.json").read_text())
            global_model = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(source / "flat_initial/global.pt"))
            models = [GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(bank / f"region_{index:03d}.pt"))
                      if region["edges"] else None for index, region in enumerate(interface["regions"])]
            high = GenerativeCognitiveMapLearner.from_state_dict(load_checkpoint(bank / "high.pt"))
            before = [parameter_hash(model) for model in [global_model, high, *models] if model is not None]
            seed_dir = graph_dir / f"seed_{seed}"
            seed_dir.mkdir()
            atomic_write_json(seed_dir / "source.json", {"bank": str(bank.resolve()),
                "weights": {path.name: sha256_file(path) for path in bank.glob("*.pt")}})
            for planner in ("cml", "flow", "dijkstra"):
                for feedback in (False, True):
                    path = seed_dir / f"{planner}_feedback_{int(feedback)}.jsonl.gz"
                    records = []
                    with gzip.open(path, "xt", encoding="utf-8") as stream:
                        for index, (start, goal) in enumerate(splits["test"]):
                            result = evaluate_interface_feedback(graph, interface, global_model, models, high,
                                start=start, goal=goal, planner=planner, feedback=feedback, seed=seed + index)
                            result["shortest_steps_audit_only"] = int(distances[start, goal])
                            stream.write(json.dumps(result, allow_nan=False) + "\n")
                            records.append(result)
                    summary["blocks"].append({"graph": graph_index, "seed": seed, "planner": planner, "feedback": feedback,
                        "tasks": len(records), "successes": sum(row["success"] for row in records),
                        "replans": sum(len(row["attempts"]) - 1 for row in records),
                        "failed_macro_constraints": sum(len(row["blocked_macros"]) for row in records),
                        "fine_steps": sum(row["graph_steps"] for row in records),
                        "statuses": dict(Counter(row["status"] for row in records)), "file": str(path), "sha256": sha256_file(path)})
                    print(json.dumps(summary["blocks"][-1]), flush=True)
                    atomic_write_json(args.output / "summary.json", summary)
            if before != [parameter_hash(model) for model in [global_model, high, *models] if model is not None]:
                raise RuntimeError("Feedback changed frozen model weights")
    summary.update(status="completed", elapsed_seconds=perf_counter() - started)
    atomic_write_json(args.output / "summary.json", summary)
    return 0
