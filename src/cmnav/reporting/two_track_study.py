"""Compact tables and scientific figures for the two-track research pilot."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def write_table(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(output / "source")
    names = ["adaptive_main", "structure_controls", "visual_features", "visual_association", "visual_duplicate_stress",
             "visual_prediction_ablation", "interface_feedback", "identity_closure", "identity_closure_goal_audit"]
    summaries = {name: json.loads((run / name / "summary.json").read_text()) for name in names}
    if any(data["status"] != "completed" for data in summaries.values()):
        raise ValueError("Report requires completed source runs")
    audits = {name: json.loads((run / name / "audit.json").read_text())
              for name in ("independent_audit_v2", "independent_visual_audit")}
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
    axes[0].set_title("Exhaustive current-reference linear CML\n171,550 baseline-reachable observation pairs")
    axes[0].set_ylabel("Successful queries (%)")
    axes[0].set_xlabel("Additional exact-pose identity pairs revealed (%)")
    axes[0].legend(fontsize=7)
    sample_rows = sorted(summaries["identity_closure"]["rows"], key=lambda row: row["fraction"])
    for method, color in (("linear_current", "#2563eb"), ("linear_initial", "#d97706"), ("nonnegative_initial", "#059669")):
        axes[1].plot(fractions, [100 * row["successes"][method] / summaries["identity_closure"]["queries"] for row in sample_rows],
                     marker="o", label=method, color=color)
    axes[1].set_title("Matched 48-query mechanism probe\nIdeal encoding, calibrated inverse / constrained flow")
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
