"""Frozen RGB features and paired history/prediction association experiments."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tarfile
from time import perf_counter
import traceback
import uuid

import numpy as np
import torch

from cmnav.data.visual_trajectories import read_visual_session, causal_history, cross_trajectory_candidates
from cmnav.evaluation.visual_stitching import audit_session_geometry, association_metrics, composition_queries, evaluate_composition, select_precision_threshold
from cmnav.methods.contextual_transition import ContextualTransitionLearner, fit_visual_projection, project_visual
from cmnav.methods.frozen_vision import extract_dinov2
from cmnav.runtime.artifacts import atomic_write_json, sha256_file
from cmnav.runtime.source_snapshot import archive_package_sources


def feature_session(spec, cache):
    session = read_visual_session(spec["learning_manifest"])
    arrays = np.load(cache / spec["name"] / "features.npz", allow_pickle=False)
    metadata = json.loads((cache / spec["name"] / "features.json").read_text())
    if metadata["manifest_sha256"] != session["manifest_sha256"]:
        raise ValueError("Feature cache belongs to a different sealed session")
    features = arrays["features"]
    if len(features) != len(session["frames"]):
        raise ValueError("Feature and observation counts differ")
    history, actions = causal_history(features, session["trajectories"], session["transitions"])
    pairs = cross_trajectory_candidates(features, [row["trajectory"] for row in session["frames"]])
    return {"spec": spec, "session": session, "features": features, "history": history, "actions": actions,
            "pairs": pairs, "checksums": metadata["image_sha256"], "cache_sha256": sha256_file(cache / spec["name"] / "features.npz")}


def base_scores(data):
    source, target = data["pairs"][:, 0], data["pairs"][:, 1]
    visual = np.sum(data["features"][source] * data["features"][target], axis=1)
    context = np.sum(data["history"][source] * data["history"][target], axis=1)
    action_agreement = 1. - .5 * np.abs(data["actions"][source] - data["actions"][target]).sum(axis=1)
    return visual, .75 * context + .25 * action_agreement


def tune_weight(visual, additional, labels, weights, precision):
    candidates = []
    for weight in weights:
        scores = (1. - weight) * visual + weight * additional
        calibration = select_precision_threshold(scores, labels, precision=precision)
        candidates.append({"weight": weight, **calibration})
    chosen = max(candidates, key=lambda row: (row["true_positive"], row["precision"] or 0., -row["weight"]))
    return chosen, candidates


def features_main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.visual_stitching_protocol.v1":
        raise ValueError("Unsupported visual stitching protocol")
    if sha256_file(Path(protocol["encoder_weights"])) != protocol["encoder_weights_sha256"]:
        raise ValueError("Visual encoder weights differ from the registered fingerprint")
    directory = args.output or Path("outputs/visual_features") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write_json(directory / "protocol.json", protocol)
    archive_package_sources(directory / "source")
    torch.set_num_threads(1)
    if protocol["device"].startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested visual extraction GPU is unavailable")
    started = perf_counter()
    summary = {"schema": "cmnav.visual_features_run.v1", "status": "running", "sessions": []}
    try:
        for spec in protocol["sessions"]:
            session = read_visual_session(spec["learning_manifest"])
            output = directory / spec["name"]
            output.mkdir()
            features, checksums, metadata = extract_dinov2(session["frames"], repository=protocol["encoder_repository"],
                commit=protocol["encoder_commit"], weights=protocol["encoder_weights"], device=protocol["device"],
                batch_size=protocol["batch_size"])
            np.savez_compressed(output / "features.npz", features=features)
            atomic_write_json(output / "features.json", {**metadata, "image_sha256": checksums,
                "manifest_sha256": session["manifest_sha256"], "frames": session["frames"],
                "input_protocol": session["information"], "role": spec["role"]})
            summary["sessions"].append({"name": spec["name"], "role": spec["role"], "frames": len(features),
                "feature_sha256": sha256_file(output / "features.npz"), "seconds": metadata["seconds"]})
            atomic_write_json(directory / "summary.json", summary)
        source = Path(protocol["encoder_repository"])
        with tarfile.open(directory / "encoder_source.tar.gz", "x:gz") as archive:
            for path in sorted(source.rglob("*.py")):
                archive.add(path, arcname=str(path.relative_to(source)), recursive=False)
            archive.add(source / "LICENSE", arcname="LICENSE", recursive=False)
        shutil.copy2(protocol["encoder_weights"], directory / "encoder_weights.pth")
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        summary["elapsed_seconds"] = perf_counter() - started
        atomic_write_json(directory / "summary.json", summary)
    return 0


def duplicate_stress_main(argv=None):
    parser = argparse.ArgumentParser(description="Frozen-score stress test excluding byte-identical RGB matches")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    datasets = []
    for spec in protocol["sessions"]:
        data = feature_session(spec, args.features)
        source = np.load(args.source_run / spec["name"] / "association_scores.npz", allow_pickle=False)
        if not np.array_equal(source["pairs"], data["pairs"]):
            raise ValueError("Stress test candidate pairs changed")
        keep = np.asarray([data["checksums"][first] != data["checksums"][second] for first, second in data["pairs"]])
        data["removed_duplicate_pairs"] = int((~keep).sum())
        data["pairs"] = data["pairs"][keep]
        data["scores"] = {name: source[name][keep] for name in source.files if name != "pairs"}
        data["geometry"] = audit_session_geometry(data["session"])
        data["queries"] = composition_queries(data["session"], spec["task_suite"])
        datasets.append(data)
    development = next(data for data in datasets if data["spec"]["role"] == "development")
    pairs = development["pairs"]
    labels = development["geometry"]["state_proxy"][pairs[:, 0], pairs[:, 1]]
    selections = {name: select_precision_threshold(scores, labels, precision=protocol["development_precision"])
                  for name, scores in development["scores"].items()}
    atomic_write_json(args.output / "threshold_selection.json", selections)
    records = []
    for data in datasets:
        target = args.output / data["spec"]["name"]
        target.mkdir()
        for name, scores in data["scores"].items():
            threshold = selections[name]["threshold"]
            metrics = association_metrics(data["pairs"], scores, data["geometry"], data["checksums"], threshold)
            routes = evaluate_composition(data["session"], data["pairs"], scores >= threshold, data["geometry"], data["queries"])
            atomic_write_json(target / (name + "_routes.json"), routes)
            records.append({"session": data["spec"]["name"], "role": data["spec"]["role"], "method": name,
                "removed_duplicate_pairs": data["removed_duplicate_pairs"], "association": metrics,
                "composition": {key: value for key, value in routes.items() if key != "queries"}})
    atomic_write_json(args.output / "summary.json", {"schema": "cmnav.visual_duplicate_stress.v1", "status": "completed",
        "blocks": records, "post_hoc": True, "source_run": str(args.source_run.resolve()),
        "training_added": 0, "changes": "remove_byte_identical_candidate_links;refit_thresholds_only_on_development;keep_original_mixing_weights",
        "limitation": "changes_experience_graph_hypotheses;not_independent_confirmation_or_natural_viewpoint_dataset"})
    return 0


def prediction_ablation_main(argv=None):
    parser = argparse.ArgumentParser(description="Primitive constant increment versus state-conditioned visual prediction")
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    archive_package_sources(args.output / "source")
    torch.set_num_threads(1)
    started = perf_counter()
    datasets = [feature_session(spec, args.features) for spec in protocol["sessions"]]
    train = next(data for data in datasets if data["spec"]["role"] == "train")
    development = next(data for data in datasets if data["spec"]["role"] == "development")
    saved = torch.load(args.source_run / f"predictor_{protocol['seeds'][0]}.pt", map_location="cpu", weights_only=True)
    projection = {key: value.numpy() if isinstance(value, torch.Tensor) else value for key, value in saved["projection"].items()}
    history_choice = json.loads((args.source_run / "baseline_selection.json").read_text())["history"]
    for data in datasets:
        data["states"] = project_visual(data["features"], projection)
        visual, history = base_scores(data)
        data["history_scores"] = (1. - history_choice["weight"]) * visual + history_choice["weight"] * history
        data["geometry"] = audit_session_geometry(data["session"])
        data["queries"] = composition_queries(data["session"], data["spec"]["task_suite"])
    transitions = train["session"]["transitions"]
    difference = train["states"][transitions[:, 2]] - train["states"][transitions[:, 0]]
    constants = np.stack([difference[transitions[:, 1] == action].mean(axis=0) for action in range(3)])
    np.save(args.output / "constant_primitive_increments.npy", constants)
    variants = [("constant_primitive_increment", None)]
    for seed in protocol["seeds"]:
        model = ContextualTransitionLearner(len(projection["scales"]), seed=seed)
        training = model.fit(train["states"], np.zeros_like(train["states"]), transitions, epochs=protocol["prediction_epochs"])
        model.save(args.output / f"state_only_{seed}.pt", projection)
        atomic_write_json(args.output / f"state_only_{seed}_training.json", training)
        variants.append((f"state_only_{seed}", model))
    blocks, validation, choices = [], [], {}
    for name, model in variants:
        scores_by_session = {}
        for data in datasets:
            states = data["states"]
            records = data["session"]["transitions"]
            actual = states[records[:, 2]] - states[records[:, 0]]
            if model is None:
                signature = states[:, None, :] + constants[None, :, :]
                signature = signature.reshape(len(states), -1)
                signature /= np.maximum(np.linalg.norm(signature, axis=1, keepdims=True), 1e-12)
                diagnostics = {"forward_mse": float(np.mean((actual - constants[records[:, 1]]) ** 2)),
                               "zero_increment_mse": float(np.mean(actual ** 2))}
            else:
                signature = model.signatures(states, np.zeros_like(states))
                observed, inputs = model.inputs(states, np.zeros_like(states))
                diagnostics = model.diagnostics(observed, inputs, torch.as_tensor(records))
            validation.append({"method": name, "session": data["spec"]["name"], "role": data["spec"]["role"], **diagnostics})
            pairs = data["pairs"]
            scores_by_session[data["spec"]["name"]] = np.sum(signature[pairs[:, 0]] * signature[pairs[:, 1]], axis=1)
        pairs = development["pairs"]
        labels = development["geometry"]["state_proxy"][pairs[:, 0], pairs[:, 1]]
        chosen, trials = tune_weight(development["history_scores"], scores_by_session[development["spec"]["name"]],
                                     labels, protocol["prediction_weights"], protocol["development_precision"])
        choices[name] = {"chosen": chosen, "trials": trials}
        for data in datasets:
            scores = (1. - chosen["weight"]) * data["history_scores"] + chosen["weight"] * scores_by_session[data["spec"]["name"]]
            metrics = association_metrics(data["pairs"], scores, data["geometry"], data["checksums"], chosen["threshold"])
            routes = evaluate_composition(data["session"], data["pairs"], scores >= chosen["threshold"], data["geometry"], data["queries"])
            target = args.output / data["spec"]["name"]
            target.mkdir(exist_ok=True)
            atomic_write_json(target / (name + "_routes.json"), routes)
            np.save(target / (name + "_scores.npy"), scores)
            blocks.append({"session": data["spec"]["name"], "role": data["spec"]["role"], "method": name,
                           "association": metrics, "composition": {key: value for key, value in routes.items() if key != "queries"}})
    atomic_write_json(args.output / "selection.json", choices)
    atomic_write_json(args.output / "prediction_validation.json", validation)
    atomic_write_json(args.output / "summary.json", {"schema": "cmnav.visual_prediction_ablation.v1", "status": "completed",
        "blocks": blocks, "post_hoc": True, "elapsed_seconds": perf_counter() - started,
        "source_run": str(args.source_run.resolve()),
        "scope": "same_frozen_visual_projection;best_least_squares_constant_action_increment;state_conditioned_local_delta_probe",
        "limitation": "reuses_primary_heldout_and_transfer_sessions_for_post_hoc_diagnosis;not_new_independent_confirmation"})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("schema") != "cmnav.visual_stitching_protocol.v1":
        raise ValueError("Unsupported visual stitching protocol")
    directory = args.output or Path("outputs/visual_stitching") / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True, exist_ok=False)
    atomic_write_json(directory / "protocol.json", protocol)
    archive_package_sources(directory / "source")
    torch.set_num_threads(1)
    started = perf_counter()
    summary = {"schema": "cmnav.visual_stitching_run.v1", "status": "running", "blocks": [],
               "scope": "offline_visual_association_and_route_composition;not_physical_navigation", "training": []}
    try:
        datasets = [feature_session(spec, args.features) for spec in protocol["sessions"]]
        train = next(data for data in datasets if data["spec"]["role"] == "train")
        development = next(data for data in datasets if data["spec"]["role"] == "development")
        projection = fit_visual_projection(train["features"], protocol["state_dimension"])
        for data in datasets:
            data["states"] = project_visual(data["features"], projection)
            data["projected_history"] = project_visual(data["history"], projection)
            data["visual_scores"], data["history_scores"] = base_scores(data)
        for data in datasets:
            data["geometry"] = audit_session_geometry(data["session"])
            data["queries"] = composition_queries(data["session"], data["spec"]["task_suite"])
            pairs = data["pairs"]
            data["labels"] = data["geometry"]["state_proxy"][pairs[:, 0], pairs[:, 1]]
        base_calibration = select_precision_threshold(development["visual_scores"], development["labels"],
                                                     precision=protocol["development_precision"])
        history_choice, history_trials = tune_weight(development["visual_scores"], development["history_scores"],
            development["labels"], protocol["history_weights"], protocol["development_precision"])
        atomic_write_json(directory / "baseline_selection.json", {"visual": base_calibration, "history": history_choice,
            "history_trials": history_trials, "privileged_use": "development_pose_labels_select_thresholds_only;not_predictor_training",
            "test_labels_used": False})
        predictions = []
        for seed in protocol["seeds"]:
            model = ContextualTransitionLearner(len(projection["scales"]), seed=seed, device=protocol["prediction_device"])
            training = model.fit(train["states"], train["projected_history"], train["session"]["transitions"],
                                 epochs=protocol["prediction_epochs"])
            model.save(directory / f"predictor_{seed}.pt", projection)
            atomic_write_json(directory / f"predictor_{seed}_training.json", training)
            summary["training"].append(training)
            validation = []
            for data in datasets:
                source, target = data["pairs"][:, 0], data["pairs"][:, 1]
                signature = model.signatures(data["states"], data["projected_history"])
                untrained = model.signatures(data["states"], data["projected_history"], trained=False)
                data[f"prediction_{seed}"] = np.sum(signature[source] * signature[target], axis=1)
                data[f"untrained_{seed}"] = np.sum(untrained[source] * untrained[target], axis=1)
                validation_states, validation_inputs = model.inputs(data["states"], data["projected_history"])
                validation.append({"session": data["spec"]["name"], "role": data["spec"]["role"],
                    **model.diagnostics(validation_states, validation_inputs,
                        torch.as_tensor(data["session"]["transitions"], device=model.device))})
            atomic_write_json(directory / f"predictor_{seed}_validation.json", validation)
            history_dev = ((1. - history_choice["weight"]) * development["visual_scores"] +
                           history_choice["weight"] * development["history_scores"])
            choice, trials = tune_weight(history_dev, development[f"prediction_{seed}"], development["labels"],
                                        protocol["prediction_weights"], protocol["development_precision"])
            untrained_choice, untrained_trials = tune_weight(history_dev, development[f"untrained_{seed}"], development["labels"],
                                        protocol["prediction_weights"], protocol["development_precision"])
            predictions.append((seed, choice, untrained_choice))
            atomic_write_json(directory / f"predictor_{seed}_selection.json", {"chosen": choice, "trials": trials,
                "test_labels_used": False, "state_projection_fit_session": train["spec"]["name"],
                "untrained_control": untrained_choice, "untrained_trials": untrained_trials})
        for data in datasets:
            session_dir = directory / data["spec"]["name"]
            session_dir.mkdir()
            history_scores = ((1. - history_choice["weight"]) * data["visual_scores"] +
                              history_choice["weight"] * data["history_scores"])
            methods = [("visual", data["visual_scores"], base_calibration["threshold"]),
                       ("history", history_scores, history_choice["threshold"])]
            for seed, trained_choice, untrained_choice in predictions:
                for label, choice in (("prediction", trained_choice), ("untrained", untrained_choice)):
                    scores = (1. - choice["weight"]) * history_scores + choice["weight"] * data[f"{label}_{seed}"]
                    methods.append((f"{label}_{seed}", scores, choice["threshold"]))
            np.savez_compressed(session_dir / "association_scores.npz", pairs=data["pairs"],
                                **{name: scores for name, scores, _ in methods})
            atomic_write_json(session_dir / "queries.json", data["queries"])
            for name, scores, threshold in methods:
                metrics = association_metrics(data["pairs"], scores, data["geometry"], data["checksums"], threshold)
                routes = evaluate_composition(data["session"], data["pairs"], scores >= threshold,
                                              data["geometry"], data["queries"])
                atomic_write_json(session_dir / (name + "_routes.json"), routes)
                block = {"session": data["spec"]["name"], "role": data["spec"]["role"], "method": name,
                         "association": metrics, "composition": {key: value for key, value in routes.items() if key != "queries"},
                         "features_sha256": data["cache_sha256"]}
                summary["blocks"].append(block)
                print(json.dumps({"session": block["session"], "method": name, "precision": metrics["precision"],
                                  "selected": metrics["selected"], "routes": routes["routes_found"],
                                  "strict_routes": routes["routes_with_only_exact_pose_links"]}), flush=True)
            oracle_pairs = np.argwhere(data["geometry"]["cross"] & data["geometry"]["exact_identity"])
            for name, pairs in (("no_association", np.empty((0, 2), dtype=int)), ("oracle_exact_identity", oracle_pairs)):
                routes = evaluate_composition(data["session"], pairs, np.ones(len(pairs), dtype=bool), data["geometry"], data["queries"])
                atomic_write_json(session_dir / (name + "_routes.json"), routes)
            atomic_write_json(session_dir / "data_audit.json", {
                "frames": len(data["features"]), "trajectories": len(data["session"]["trajectories"]),
                "all_cross_pairs": data["geometry"]["all_cross_pairs"], "oracle_exact_pairs": len(oracle_pairs),
                "state_proxy_pairs": int(np.count_nonzero(data["geometry"]["cross"] & data["geometry"]["state_proxy"])),
                "same_place_other_heading_pairs": int(np.count_nonzero(data["geometry"]["cross"] & data["geometry"]["same_place_other_heading"])),
                "candidate_pairs": len(data["pairs"]), "manifest_sha256": data["session"]["manifest_sha256"]})
        summary["status"] = "completed"
    except BaseException as error:
        summary.update(status="failed", error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        summary["elapsed_seconds"] = perf_counter() - started
        atomic_write_json(directory / "summary.json", summary)
    return 0
