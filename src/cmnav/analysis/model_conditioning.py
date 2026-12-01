"""Observed inverse-conditioning and model-error census for frozen checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def checkpoint_conditioning(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoding = state["Q"].numpy().astype(np.float64)
    edges = np.asarray(state["edges"], dtype=np.int64)
    difference = encoding[:, edges[:, 1]] - encoding[:, edges[:, 0]]
    singular = np.linalg.svd(difference, compute_uv=False)
    retained = singular[singular > singular[0] * 1e-10]
    rank = len(retained)
    condition = float(retained[0] / retained[-1]) if rank else None
    parent = list(range(state["n_states"]))
    def representative(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    for source, target in edges:
        parent[representative(int(target))] = representative(int(source))
    incidence_rank = state["n_states"] - len({representative(node) for node in parent})
    residual = state["W"].numpy().astype(np.float64) @ difference - np.eye(len(edges))
    forward = state["V"].numpy().astype(np.float64) - difference
    availability = (state["G"] @ state["Q"]).numpy() >= .5
    true_availability = np.zeros_like(availability)
    true_availability[np.arange(len(edges)), edges[:, 0]] = True
    return {"states": state["n_states"], "actions": len(edges), "dimension": state["dimension"],
        "difference_rank": rank, "incidence_rank": incidence_rank, "difference_condition": condition,
        "unweighted_readout_Hessian_condition": condition ** 2 if condition is not None else None,
        "relative_inverse_squared_error": float(np.sum(residual ** 2) / len(edges)),
        "numerical_rank_relative_error_floor": (len(edges) - rank) / len(edges),
        "relative_forward_squared_error": float(np.sum(forward ** 2) / max(np.sum(difference ** 2), 1e-30)),
        "prototype_G_false_positive": int(np.count_nonzero(availability & ~true_availability)),
        "prototype_G_false_negative": int(np.count_nonzero(~availability & true_availability)),
        "source_sha256": sha256_file(path)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if json.loads((args.continuation / "summary.json").read_text())["status"] != "completed":
        raise ValueError("Conditioning analysis requires completed training")
    protocol = json.loads((args.continuation / "protocol.json").read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    rows = []
    for source_path in sorted(args.continuation.glob("graph_*/seed_*/*/source.json")):
        arm = source_path.parent
        source = json.loads(source_path.read_text())
        for phase, directory in (("before", Path(source["path"])), ("after", arm / f"extra_{protocol['continuation_epochs'][-1]:04d}")):
            for path in sorted(directory.glob("*.pt")):
                rows.append({"arm": str(arm), "phase": phase, "model": path.stem,
                             "kind": "high" if path.stem == "high" else "global" if path.stem == "global" else "regional",
                             **checkpoint_conditioning(path)})
    with (args.output / "conditioning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    atomic_write_json(args.output / "summary.json", {"status": "completed", "models_checked": len(rows),
        "scope": "observational_census;not_a_causal_intervention_on_condition_number",
        "definitions": {"difference": "Q_target-Q_source", "condition": "largest / smallest singular value retained at relative cutoff 1e-10",
            "inverse_error": "||W D-I||_F^2 / number_of_actions", "error_floor": "(actions-numerical_rank(D))/actions",
            "Hessian": "unweighted_frozen_D_least_squares;actual_training_has_trajectory_weighting_and_joint_Q_updates",
            "G": "CPU_float32_gate_on_observed_Q_prototypes;not_every_imagined_latent_state"}})
    print(f"Conditioning census: {len(rows)} frozen models", flush=True)
    return 0
