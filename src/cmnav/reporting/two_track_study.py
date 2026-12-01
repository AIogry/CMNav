"""Compact tables and scientific figures for the two-track research pilot."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np

from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def write_table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_study_breakdowns(run, output):
    """Post-hoc length, failure-stage and storage summaries of frozen runs."""
    import torch
    from cmnav.analysis.two_track_audit import audit_visual_associations, execution_prefix

    sources = {}
    def read_census(name):
        path = run / name / "task_census.csv"
        if json.loads((run / name / "audit.json").read_text())["status"] != "passed":
            raise ValueError("Breakdowns require a passed source census audit")
        sources[str(path)] = sha256_file(path)
        with path.open() as stream:
            return list(csv.DictReader(stream))

    all_rows = read_census("independent_audit_v2") + read_census("training_confirmation_audit_v2")
    groups = defaultdict(list)
    bounds = [(4, "1-4"), (16, "5-16"), (64, "17-64"), (256, "65-256"), (float("inf"), "257+")]
    for row in all_rows:
        if row["split"] in {"train", "development"}:
            continue
        length = int(row["shortest_steps"])
        if length <= 0:
            raise ValueError("Expected distinct reachable start/goal observations")
        label = next(label for upper, label in bounds if length <= upper)
        key = tuple(row[name] for name in ("stage", "graph", "bank", "split", "method", "condition"))
        groups[key + (label,)].append(row)
    strata = []
    for key, rows in sorted(groups.items()):
        successful = [row for row in rows if row["success"] == "True"]
        strata.append({**dict(zip(("stage", "graph", "bank", "split", "method", "condition", "length_bin"), key)),
            "tasks": len(rows), "successes": len(successful), "success_rate": len(successful) / len(rows),
            "mean_reference_steps": float(np.mean([int(row["shortest_steps"]) for row in rows])),
            "mean_executed_steps_including_failure": float(np.mean([int(row["graph_steps"]) for row in rows])),
            "mean_successful_stretch": float(np.mean([int(row["graph_steps"]) / int(row["shortest_steps"])
                                                      for row in successful])) if successful else None})
    write_table(output / "query_length_strata.csv", strata)
    # Every group remains within a scene, seed, bank, cohort and condition.
    assert sum(row["tasks"] for row in strata) == sum(row["split"] not in {"train", "development"} for row in all_rows)

    failures, terminations = Counter(), Counter()
    failure_examples, checked = [], 0
    summary_path = run / "adaptive_main/summary.json"
    sources[str(summary_path)] = sha256_file(summary_path)
    for block in json.loads(summary_path.read_text())["blocks"]:
        if block["split"] != "test":
            continue
        path = Path(block["file"])
        if sha256_file(path) != block["sha256"]:
            raise AssertionError("A frozen execution log changed")
        graph = next(part for part in Path(block["bank"]).parts if part.startswith("graph_"))
        seed = next(part for part in Path(block["bank"]).parts if part.startswith("seed_"))
        prefix = (graph, seed, Path(block["bank"]).name, block["method"], block["condition"])
        statuses = Counter()
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for index, line in enumerate(stream):
                row = execution_prefix(line)
                checked += 1
                statuses[row["status"]] += 1
                if row["success"]:
                    continue
                stage = row.get("failure_stage", "not_recorded")
                failures[prefix + (stage, row["status"])] += 1
                # This saved schema has one scalar termination field per imagined candidate.
                reasons = re.findall(r'"termination":\s*"([^"\\]+)"', line)
                if block["method"].startswith("gcml"):
                    # Check a representative full parse against the lightweight extraction.
                    if len(failure_examples) < 12:
                        full = json.loads(line)
                        candidates = (full.get("high_plan") or {}).get("planning", {}).get("candidates", [])
                        if reasons != [candidate["termination"] for candidate in candidates]:
                            raise AssertionError("Candidate termination extraction disagrees with JSON structure")
                        failure_examples.append({"file": str(path), "record_index": index,
                            "start": row["start"], "goal": row["goal"], "failure_stage": stage,
                            "status": row["status"], "candidate_terminations": reasons})
                terminations.update({prefix + (reason,): count for reason, count in Counter(reasons).items()})
        if dict(statuses) != block["statuses"]:
            raise AssertionError("Failure-stage census changed the original outcome totals")
    failure_rows = [{**dict(zip(("graph", "seed", "bank", "method", "condition", "failure_stage", "status"), key)),
                     "tasks": count} for key, count in sorted(failures.items())]
    termination_rows = [{**dict(zip(("graph", "seed", "bank", "method", "condition", "candidate_termination"), key)),
                         "candidates": count} for key, count in sorted(terminations.items())]
    write_table(output / "primary_failure_stages.csv", failure_rows)
    write_table(output / "failed_task_imagination_terminations.csv", termination_rows)
    atomic_write_json(output / "failure_examples.json", failure_examples)

    visual = audit_visual_associations(run)
    atomic_write_json(output / "visual_pair_audit.json", visual)
    categories = [{"session": block["session"], "method": block["method"], "category": label, **counts}
                  for block in visual["blocks"] for label, counts in block["pair_categories"].items()]
    write_table(output / "visual_pair_categories.csv", categories)

    memory = []
    protocol = json.loads((run / "training_continuation/protocol.json").read_text())
    for source in sorted((run / "training_continuation").glob("graph_*/seed_*/*/source.json")):
        bank = source.parent / f"extra_{protocol['continuation_epochs'][-1]:04d}"
        files = sorted(bank.glob("*.pt"))
        parameter_count = tensor_bytes = 0
        for path in files:
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            parameter_count += sum(checkpoint[key].numel() for key in ("Q", "V", "W", "G"))
            tensor_bytes += sum(checkpoint[key].numel() * checkpoint[key].element_size() for key in ("Q", "V", "W", "G"))
        interface = json.loads((bank / "interface.json").read_text())
        graph_name, seed_name, arm = source.parts[-4:-1]
        memory.append({"graph": graph_name, "seed": seed_name, "arm": arm,
            "checkpoint_models": len(files), "tensor_parameters": parameter_count, "tensor_bytes": tensor_bytes,
            "serialized_checkpoint_bytes": sum(path.stat().st_size for path in files),
            "serialized_interface_and_partition_bytes": sum((bank / name).stat().st_size for name in ("interface.json", "partition.json")),
            "shared_source_graph_json_bytes": (run / "adaptive_main" / graph_name / "graph.json").stat().st_size,
            "regions": len(interface["regions"]), "ports": len(interface["port_nodes"]), "macro_edges": len(interface["edges"]),
            "stored_local_distance_scalars": sum(len(row) for row in interface["local_distances"]),
            "scope": "stored_bank_tensors_and_JSON;not_peak_RAM;excludes_training_snapshots_and_shared_reference_model"})
    write_table(output / "bank_storage.csv", memory)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = {"flat_d1000": "Flat 1000", "flat_d2000": "Flat 2000", "balanced_bfs": "Fixed BFS",
              "spectral_connected": "Fixed spectral", "adaptive_proposal": "Adaptive proposal"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for graph, axis in enumerate(axes):
        rows = [row for row in strata if row["stage"] == "paired_training" and row["graph"] == str(graph)
                and row["condition"] == "raw" and Path(row["bank"]).name == "after"]
        bins = [label for _, label in bounds if any(row["length_bin"] == label for row in rows)]
        counts = [sum(row["tasks"] for row in rows if row["length_bin"] == label
                      and Path(row["bank"]).parent.name == "flat_d1000") for label in bins]
        for arm, label in labels.items():
            values = []
            for length_bin in bins:
                group = [row for row in rows if row["length_bin"] == length_bin and Path(row["bank"]).parent.name == arm]
                if sum(row["tasks"] for row in group) != counts[bins.index(length_bin)]:
                    raise AssertionError("Length strata differ across paired arms")
                values.append(100 * sum(row["successes"] for row in group) / sum(row["tasks"] for row in group))
            axis.plot(range(len(bins)), values, marker="o", label=label)
        axis.set_xticks(range(len(bins)), [f"{label}\nn={count}" for label, count in zip(bins, counts)])
        axis.set_title("331-state position graph" if graph == 0 else "961-state observation graph")
        axis.set_xlabel("Observed-graph shortest length (actions)")
        axis.set_ylim(-3, 103)
        axis.grid(alpha=.2)
    axes[0].set_ylabel("Successful graph executions (%)")
    handles, names = axes[0].get_legend_handles_labels()
    figure.legend(handles, names, loc="upper center", ncol=5, fontsize=9, bbox_to_anchor=(.5, 1.01))
    figure.suptitle("After additional training: identical CPU queries\nn counts executions over two seeds, not independent environments", y=1.12, fontsize=11)
    figure.tight_layout()
    figure.savefig(output / "success_by_length.png", dpi=150, bbox_inches="tight")
    plt.close(figure)
    atomic_write_json(output / "summary.json", {"status": "completed", "scope": "post_hoc_descriptive_saved_record_breakdowns;no_new_training",
        "length_bins": [label for _, label in bounds], "length_rows": len(strata),
        "length_execution_records": sum(row["tasks"] for row in strata),
        "primary_execution_records_rechecked": checked, "primary_failures": sum(failures.values()),
        "failed_task_candidate_terminations": dict(Counter({reason: sum(count for key, count in terminations.items() if key[-1] == reason)
                                                            for reason in {key[-1] for key in terminations}})),
        "visual_conditions_rechecked": len(visual["blocks"]), "banks_counted": len(memory),
        "sources": sources, "memory_scope": "tensor_bytes_and_serialized_explicit_structure;not_peak_training_or_query_RAM",
        "failure_scope": "recorded_exit_stage_and_candidate_termination;not_a_causal_gate_error_intervention",
        "bins_selected_after_observing_overall_results": True, "confidence_intervals_claimed": False})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--breakdowns-only", action="store_true")
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(output / "source")
    if args.breakdowns_only:
        write_study_breakdowns(run, output)
        print(f"Saved-record query and memory breakdowns: {output}", flush=True)
        return 0
    names = ["adaptive_main", "structure_controls", "visual_features", "visual_association", "visual_duplicate_stress",
             "visual_prediction_ablation", "interface_feedback", "identity_closure", "identity_closure_goal_audit"]
    if args.full:
        names += ["training_continuation", "paired_training", "identity_position_audit_v2", "flow_confirmation", "model_conditioning"]
    summaries = {name: json.loads((run / name / "summary.json").read_text()) for name in names}
    if any(data["status"] != "completed" for data in summaries.values()):
        raise ValueError("Report requires completed source runs")
    audit_names = ["independent_audit_v2", "independent_visual_audit"]
    confirmation_audit = "training_confirmation_audit_v2" if (run / "training_confirmation_audit_v2/audit.json").exists() else "training_confirmation_audit"
    if args.full:
        audit_names.append(confirmation_audit)
    audits = {name: json.loads((run / name / "audit.json").read_text()) for name in audit_names}
    if any(data["status"] != "passed" for data in audits.values()):
        raise ValueError("Report requires passed independent execution and visual audits")
    primary, controls = [], []
    for graph in range(2):
        for seed in (7, 17):
            source = run / "adaptive_main" / f"graph_{graph:03d}" / f"seed_{seed}"
            selection = json.loads((source / "selected_structure.json").read_text())
            selected_name = Path(selection["bank"]).name
            proposed_name = sorted(source.glob("adaptive_round_*"))[-1].name
            dimensions = {}
            for dimension in (1000, 2000):
                dimensions[dimension] = json.loads((source / f"flat_d{dimension}_selection.json").read_text())
            matched_dimension = dimensions[1000]["matched_dimension"]
            matched = json.loads((source / f"flat_d{matched_dimension}_selection.json").read_text())
            primary_methods = {"Flat warmup": "flat_initial", "Flat 1000": Path(dimensions[1000]["chosen"]).name,
                "Flat matched": Path(matched["chosen"]).name, "Flat 2000": Path(dimensions[2000]["chosen"]).name,
                "Fixed BFS": "balanced_bfs", "Fixed spectral": "spectral_connected",
                "Adaptive selected": selected_name, "Adaptive proposal": proposed_name,
                "Learned partition / scratch": "learned_partition_from_initial"}
            for label, bank in primary_methods.items():
                for condition in ("raw", "calibrated"):
                    row = next(row for row in summaries["adaptive_main"]["blocks"]
                        if f"graph_{graph:03d}/seed_{seed}/" in row["bank"] and Path(row["bank"]).name == bank
                        and row["split"] == "test" and row["method"] == "cml" and row["condition"] == condition)
                    primary.append({"graph": graph, "seed": seed, "method": label, "condition": condition,
                        "successes": row["successes"], "tasks": row["tasks"], "parameters": row["parameters"],
                        "dense_readout_macs": row["dense_readout_macs"], "actual_steps_including_failures": row["total_graph_steps"],
                        "source_bank": row["bank"]})
            control_methods = {"Topology only": "topology_only", "Static representation": "representation_only_static",
                "Adaptive proposal": "reused_" + proposed_name, "Learned partition / scratch": "reused_learned_partition_from_initial",
                "Fixed BFS": "reused_balanced_bfs", "Fixed spectral": "reused_spectral_connected",
                "Flat 1000": "reused_" + Path(dimensions[1000]["chosen"]).name,
                "Flat 2000": "reused_" + Path(dimensions[2000]["chosen"]).name}
            for label, bank in control_methods.items():
                for condition in ("raw", "calibrated"):
                    row = next(row for row in summaries["structure_controls"]["blocks"]
                        if f"graph_{graph:03d}/seed_{seed}/" in row["bank"] and Path(row["bank"]).name == bank
                        and row["method"] == "cml" and row["condition"] == condition)
                    controls.append({"graph": graph, "seed": seed, "method": label, "condition": condition,
                                     "successes": row["successes"], "tasks": row["tasks"], "parameters": row["parameters"]})
    write_table(output / "hierarchy_primary.csv", primary)
    write_table(output / "hierarchy_fresh_controls.csv", controls)
    visual = []
    for name in ("visual_association", "visual_duplicate_stress", "visual_prediction_ablation"):
        for row in summaries[name]["blocks"]:
            metric, routes = row["association"], row["composition"]
            visual.append({"stage": name, "session": row["session"], "role": row["role"], "method": row["method"],
                "selected_links": metric["selected"], "correct_proxy_links": metric["true_positive"],
                "false_proxy_links": metric["false_positive"], "precision": metric["precision"],
                "recall": metric["recall_all_cross_pairs"], "selected_exact_identity": metric["selected_exact_identity"],
                "tasks": routes["tasks"], "routes_found": routes["routes_found"],
                "routes_with_exact_links": routes["routes_with_only_exact_pose_links"]})
    write_table(output / "visual_results.csv", visual)
    validation = []
    for seed in (7, 17):
        for row in json.loads((run / "visual_association" / f"predictor_{seed}_validation.json").read_text()):
            validation.append({"method": f"state_history_{seed}", "role": row["role"],
                "forward_mse": row["forward_mse"], "persistence_mse": row["zero_increment_mse"]})
    for row in json.loads((run / "visual_prediction_ablation/prediction_validation.json").read_text()):
        validation.append({"method": row["method"], "role": row["role"], "forward_mse": row["forward_mse"],
                           "persistence_mse": row["zero_increment_mse"]})
    write_table(output / "visual_prediction_errors.csv", validation)
    feedback = [{key: row[key] for key in ("graph", "seed", "planner", "feedback", "tasks", "successes", "replans", "failed_macro_constraints", "fine_steps")}
                for row in summaries["interface_feedback"]["blocks"]]
    write_table(output / "interface_feedback.csv", feedback)
    closure = [{key: row[key] for key in ("fraction", "baseline_reachable_pairs", "linear_current_successes", "linear_current_failures",
                                        "rounded_query_successes", "physical_goal_set_successes")}
               for row in sorted(summaries["identity_closure_goal_audit"]["rows"], key=lambda row: row["fraction"])]
    write_table(output / "identity_closure_exhaustive.csv", closure)
    paired = []
    if args.full:
        for row in summaries["paired_training"]["blocks"]:
            path = Path(row["bank"])
            paired.append({"graph": int(next(part for part in path.parts if part.startswith("graph_")).split('_')[-1]),
                "seed": int(next(part for part in path.parts if part.startswith("seed_")).split('_')[-1]),
                "arm": path.parent.name, "phase": path.name, "condition": row["condition"],
                "successes": row["successes"], "tasks": row["tasks"], "parameters": row["parameters"]})
        write_table(output / "training_before_after.csv", paired)
        write_table(output / "flow_confirmation.csv", summaries["flow_confirmation"]["rows"])
        position_rows = [{"fraction": row["fraction"], "all_eligible": row["all_eligible"],
                          "initial_distance_over_1m": row["initial_distance_over_1m"],
                          "exact_position_successes": row["exact_position"]["successes"],
                          "position_radius_successes": row["position_radius_0p2"]["successes"],
                          "position_radius_distant_successes": row["position_radius_0p2"]["distant_start_successes"]}
                         for row in sorted(summaries["identity_position_audit_v2"]["rows"], key=lambda item: item["fraction"])]
        write_table(output / "identity_position_goals.csv", position_rows)
        comparisons = {}
        with (run / confirmation_audit / "task_census.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["stage"] != "paired_training" or row["condition"] != "raw":
                    continue
                path = Path(row["bank"])
                key = (row["graph"], next(part for part in path.parts if part.startswith("seed_")), path.parent.name)
                comparisons.setdefault(key, {}).setdefault(path.name, {})[(row["start"], row["goal"])] = row["success"] == "True"
        paired_changes = []
        for (graph, seed, arm), phases in comparisons.items():
            before, after = phases["before"], phases["after"]
            if before.keys() != after.keys():
                raise ValueError("Paired before/after task identities differ")
            paired_changes.append({"graph": graph, "seed": seed, "arm": arm, "tasks": len(before),
                "wins": sum(after[key] and not before[key] for key in before),
                "losses": sum(before[key] and not after[key] for key in before),
                "both_succeed": sum(before[key] and after[key] for key in before),
                "both_fail": sum(not before[key] and not after[key] for key in before)})
        write_table(output / "training_paired_changes.csv", paired_changes)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})

    def success_plot(rows, methods, filename, title):
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
        for graph, axis in enumerate(axes):
            locations = np.arange(len(methods))
            for offset, condition, color in ((-.19, "raw", "#2563eb"), (.19, "calibrated", "#d97706")):
                values = []
                for method in methods:
                    group = [row for row in rows if row["graph"] == graph and row["method"] == method and row["condition"] == condition]
                    values.append(100 * sum(row["successes"] for row in group) / sum(row["tasks"] for row in group))
                axis.bar(locations + offset, values, width=.36, label=condition, color=color)
            axis.set_xticks(locations, methods, rotation=38, ha="right")
            axis.set_title("331-state position graph" if graph == 0 else "961-state observation graph")
            axis.set_ylim(0, 105)
            axis.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Successful graph executions (%)")
        axes[1].legend(loc="upper left", fontsize=8)
        figure.suptitle(title + "\n48 endpoint pairs per graph, repeated over two model seeds", fontsize=12)
        figure.tight_layout()
        figure.savefig(output / filename)
        plt.close(figure)
    success_plot(primary, ["Flat warmup", "Flat 1000", "Flat matched", "Flat 2000", "Fixed BFS", "Fixed spectral", "Adaptive selected"],
                 "hierarchy_primary.png", "Primary hierarchy and capacity comparison")
    success_plot(controls, ["Topology only", "Static representation", "Adaptive proposal", "Learned partition / scratch", "Fixed BFS", "Flat 1000"],
                 "hierarchy_controls.png", "Post-hoc controls on fresh disjoint endpoint pairs")
    if paired:
        labels = {"flat_d1000": "Flat 1000", "flat_d2000": "Flat 2000", "balanced_bfs": "Fixed BFS",
                  "spectral_connected": "Fixed spectral", "adaptive_proposal": "Adaptive proposal",
                  "learned_partition_from_initial": "Learned partition / scratch"}
        figure, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
        for graph, axis in enumerate(axes):
            for offset, phase, color in ((-.19, "before", "#64748b"), (.19, "after", "#2563eb")):
                values = []
                for arm in labels:
                    group = [row for row in paired if row["graph"] == graph and row["arm"] == arm
                             and row["phase"] == phase and row["condition"] == "raw"]
                    values.append(100 * sum(row["successes"] for row in group) / sum(row["tasks"] for row in group))
                axis.bar(np.arange(len(labels)) + offset, values, .36, color=color, label=phase)
            axis.set_xticks(range(len(labels)), list(labels.values()), rotation=35, ha="right")
            axis.set_title("331-state position graph" if graph == 0 else "961-state observation graph")
            axis.set_ylim(0, 102)
            axis.grid(axis="y", alpha=.2)
        axes[0].set_ylabel("Successful graph executions (%)")
        axes[1].legend(loc="upper left")
        figure.suptitle("Frozen structures, +2,000 replay visits per edge\nBefore/after evaluated on identical queries and one CPU device", fontsize=12)
        figure.tight_layout()
        figure.savefig(output / "training_confirmation.png")
        plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for role, marker, label in (("heldout_session", "o", "New session / same scene"), ("transfer_scene", "s", "Different scene")):
        for method, color in (("visual", "#2563eb"), ("history", "#d97706"), ("prediction_7", "#059669"), ("untrained_7", "#7c3aed")):
            row = next(row for row in visual if row["stage"] == "visual_association" and row["role"] == role and row["method"] == method)
            axes[0].scatter(100 * row["recall"], 100 * row["precision"], marker=marker,
                            s=100 if method == "untrained_7" else 70,
                            facecolors="none" if method == "untrained_7" else color, edgecolors=color)
    axes[0].set_xlabel("Recall over cross-trajectory proxy positives (%)")
    axes[0].set_ylabel("Association precision (%)")
    axes[0].set_title("Primary visual association (seed 7 shown)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", linestyle="", color=color, label=label)
               for label, color in (("Visual", "#2563eb"), ("History", "#d97706"),
                                    ("Learned prediction", "#059669"), ("Untrained prediction", "#7c3aed"))]
    handles += [Line2D([], [], marker=marker, linestyle="", color="black", label=label)
                for marker, label in (("o", "New session"), ("s", "Different scene"))]
    axes[0].legend(handles=handles, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.3), ncol=2, frameon=False)
    axes[0].grid(alpha=.2)
    roles = ["train", "development", "heldout_session", "transfer_scene"]
    for method, color in (("constant_primitive_increment", "#475569"), ("state_only_7", "#2563eb"), ("state_history_7", "#d97706")):
        values = [next(row["forward_mse"] / row["persistence_mse"] for row in validation if row["role"] == role and row["method"] == method)
                  for role in roles]
        axes[1].plot(range(4), values, marker="o", color=color, label=method)
    axes[1].axhline(1, linestyle="--", color="black", linewidth=1, label="repeat current state")
    axes[1].set_xticks(range(4), ["Train", "Development", "New session", "New scene"], rotation=15)
    axes[1].set_ylabel("Prediction MSE / persistence MSE")
    axes[1].set_title("Prediction transfer diagnostic")
    axes[1].legend(fontsize=7)
    axes[1].grid(alpha=.2)
    figure.tight_layout()
    figure.savefig(output / "visual_association_and_prediction.png")
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    fractions = [row["fraction"] * 100 for row in closure]
    for field, label, color in (("linear_current_successes", "Exact observation goal", "#2563eb"),
                                ("physical_goal_set_successes", "Any exact-pose goal alias", "#d97706")):
        axes[0].plot(fractions, [100 * row[field] / row["baseline_reachable_pairs"] for row in closure],
                     marker="o", label=label, color=color)
    quotient = summaries["identity_closure_goal_audit"]["exact_pose_quotient"]
    axes[0].scatter([100], [100 * quotient["successes_on_same_raw_query_pairs"] / quotient["baseline_raw_query_pairs"]],
                    marker="D", s=65, color="#059669", label="All aliases merged")
    if args.full:
        position_rows = sorted(summaries["identity_position_audit_v2"]["rows"], key=lambda item: item["fraction"])
        axes[0].plot(fractions, [100 * row["position_radius_0p2"]["successes"] / row["all_eligible"] for row in position_rows],
                     marker="s", color="#7c3aed", label="Position within 0.2m (audit)")
        position_quotient = summaries["identity_position_audit_v2"]["exact_pose_quotient"]
        axes[0].scatter([100], [100 * position_quotient["position_radius_0p2"]["successes"] / quotient["baseline_raw_query_pairs"]],
                        marker="^", s=65, color="#111827", label="Merged, position-only goal")
    axes[0].set_title("Exhaustive current-reference linear CML\n171,550 baseline-reachable observation pairs")
    axes[0].set_ylabel("Successful queries (%)")
    axes[0].set_xlabel("Additional exact-pose identity pairs revealed (%)")
    axes[0].legend(fontsize=7, loc="lower left")
    sample_rows = sorted(summaries["identity_closure"]["rows"], key=lambda row: row["fraction"])
    for method, color in (("linear_current", "#2563eb"), ("linear_initial", "#d97706"), ("nonnegative_initial", "#059669")):
        axes[1].plot(fractions, [100 * row["successes"][method] / summaries["identity_closure"]["queries"] for row in sample_rows],
                     marker="o", label=method, color=color)
    axes[1].set_title("48 fixed exact-observation queries\nIdeal encoding, calibrated inverse / constrained flow")
    axes[1].set_xlabel("Additional exact-pose identity pairs revealed (%)")
    axes[1].set_ylabel("Successful queries (%)")
    axes[1].legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=.2)
        axis.set_ylim(80, 102)
    figure.tight_layout()
    figure.savefig(output / "identity_closure.png")
    plt.close(figure)
    atomic_write_json(output / "sources.json", {
        "run": str(run), "summaries": {name: sha256_file(run / name / "summary.json") for name in names},
        "audits": {name: sha256_file(run / name / "audit.json") for name in audits},
        "figures_are_descriptive": True, "confidence_intervals_claimed": False,
        "raw_images_included": False})
    print(f"Tables and scientific figures: {output}", flush=True)
    return 0
