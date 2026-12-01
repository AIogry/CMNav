"""Calibration and independent planning runs for the spatial GCML mechanism.

The readout is calibrated over known coordinate bounds by finite differences;
this workflow does not train on trajectories or use task goals for calibration.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import shutil
import time
import traceback
from typing import Any

import torch

from cmnav.data.spatial_tasks import load_spatial_problem
from cmnav.evaluation.spatial_planning import evaluate_spatial_plan
from cmnav.methods.spatial_gcml import SpatialGCML, SpatialGCMLConfig
from cmnav.planning.spatial_gcml import SpatialGCMLPlanner, SpatialPlanConfig
from cmnav.runtime.artifacts import require_within, sha256_file, write_json
from cmnav.runtime.project import checkout_root
from cmnav.runtime.provenance import runtime_versions, source_hashes
from cmnav.runtime.source_snapshot import archive_package_sources


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _device(value: str) -> torch.device:
    if value != "cpu" and not (value.startswith("cuda:") and value[5:].isdigit()):
        raise ValueError("device must be cpu or an explicitly indexed CUDA device, such as cuda:0")
    device = torch.device(value)
    if device.type == "cuda":
        if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested device {value} is unavailable; CPU fallback is forbidden")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def _base_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--problem", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path,
                        help="New directory inside this checkout's outputs/; existing paths are refused")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _run(args: argparse.Namespace, operation: str) -> Path:
    """Freeze inputs and sources, execute one capability, and retain failure records."""
    problem_path = args.problem.expanduser().resolve(strict=True)
    # Validate before allocating output; execution later reloads the frozen copy.
    load_spatial_problem(problem_path)
    output_root = checkout_root() / "outputs"
    directory = require_within(args.output.expanduser(), output_root)
    if directory == output_root.resolve():
        raise ValueError("output must be a new run directory beneath outputs/")
    if type(args.seed) is not int or not 0 <= args.seed < 2**63:
        raise ValueError("seed must be in [0, 2**63)")
    checkpoint = args.checkpoint.expanduser().resolve(strict=True) if operation == "plan" else None
    directory.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "schema": "cmnav.spatial_gcml_run.v1", "operation": operation,
        "status": "initializing", "started_at_utc": _utc(),
        "information_protocol": "known_rectangle_geometry_assisted_position_planning_v1",
        "model_mechanism": "grid_cell_encoding_with_finite_difference_readout",
        "trajectory_training_performed": False, "obstacle_cells_excluded_from_calibration": False,
        "task_goals_used_for_calibration": False, "requested_device": args.device,
        "tasks": [],
    }
    input_identities: dict[str, Any] = {}
    package_before: dict[str, str] = {}
    write_json(directory / "summary.json", summary)
    try:
        input_identities["problem"] = {"path": str(problem_path), "sha256": sha256_file(problem_path)}
        shutil.copyfile(problem_path, directory / "problem.json")
        if sha256_file(directory / "problem.json") != input_identities["problem"]["sha256"]:
            raise RuntimeError("Problem changed while freezing its input copy")
        spatial_map, tasks = load_spatial_problem(directory / "problem.json")
        if args.seed + len(tasks) - 1 >= 2**63:
            raise ValueError("Per-task seed derivation would exceed the supported seed range")
        summary.update(map_fingerprint=spatial_map.fingerprint, task_count=len(tasks))
        if checkpoint is not None:
            input_identities["checkpoint"] = {"path": str(checkpoint), "sha256": sha256_file(checkpoint)}
        write_json(directory / "inputs.json", input_identities)
        package_before = source_hashes()
        archive_package_sources(directory, entrypoints=(Path(__file__).resolve(),))
        if package_before != source_hashes():
            raise RuntimeError("Source package changed while freezing the run")
        config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        config.update(operation=operation, output=str(directory), problem=str(problem_path))
        write_json(directory / "config.json", config)
        requested_device = _device(args.device)
        runtime = runtime_versions()
        runtime.update(requested_device=str(requested_device), torch_cuda_version=torch.version.cuda,
                       cpu_fallback=False, torch_num_threads=torch.get_num_threads(),
                       device_name=(torch.cuda.get_device_name(requested_device)
                                    if requested_device.type == "cuda" else "cpu"))
        summary["status"] = "running"
        write_json(directory / "summary.json", summary)
        if operation == "calibrate":
            model_config = SpatialGCMLConfig(
                n_grid_cells=args.n_grid_cells, retained_fraction=args.retained_fraction,
                scale_min=args.scale_min, scale_max=args.scale_max,
                phase_bounds=tuple(args.phase_bounds), seed=args.seed, dtype=args.dtype,
            )
            model = SpatialGCML(model_config, device=str(requested_device))
            summary["algorithm_reference"] = model.source_metadata
            runtime.update(actual_device=str(model.device), actual_dtype=str(model.dtype))
            write_json(directory / "runtime.json", runtime)
            write_json(directory / "model_config.json", asdict(model_config))
            calibration = model.calibrate_readout(spatial_map.bounds, resolution=args.resolution,
                                                 batch_size=args.batch_size)
            model.save(directory / "model.pt")
            summary.update(calibration=calibration, checkpoint="model.pt", tasks_evaluated=0,
                           calibration_bounds=model.calibration_bounds,
                           calibration_resolution=model.calibration_resolution,
                           is_calibrated=model.is_calibrated)
        else:
            model = SpatialGCML.load(checkpoint, device=str(requested_device))
            summary["algorithm_reference"] = model.source_metadata
            if sha256_file(checkpoint) != input_identities["checkpoint"]["sha256"]:
                raise RuntimeError("Checkpoint changed while loading")
            if not model.is_calibrated:
                raise ValueError("Planning requires a calibrated spatial GCML checkpoint")
            runtime.update(actual_device=str(model.device), actual_dtype=str(model.dtype))
            write_json(directory / "runtime.json", runtime)
            write_json(directory / "model_config.json", asdict(model.config))
            planner_config = SpatialPlanConfig(
                candidate_count=args.candidate_count, max_steps=args.max_steps,
                step_size=args.step_size, goal_tolerance=args.goal_tolerance,
                noise_std=args.noise_std, seed=args.seed, stall_steps=args.stall_steps,
                allow_sliding=not args.no_sliding, shorten_factors=tuple(args.shorten_factors),
                record_trace=not args.no_trace,
            )
            write_json(directory / "planner_config.json", asdict(planner_config))
            planner = SpatialGCMLPlanner(model, spatial_map, planner_config)
            planning_directory = directory / "planning"
            planning_directory.mkdir()
            for index, task in enumerate(tasks):
                task_seed = args.seed + index
                result = planner.plan(task.start, task.goal, seed=task_seed).to_dict()
                evaluation = evaluate_spatial_plan(result, spatial_map, task, args.goal_tolerance)
                artifact = f"planning/task_{index:04d}.json"
                write_json(directory / artifact, {"task": asdict(task), "task_seed": task_seed,
                                                 "result": result, "evaluation": evaluation})
                summary["tasks"].append({"index": index, **asdict(task), "task_seed": task_seed,
                                         "planning_artifact": artifact, "evaluation": evaluation})
                write_json(directory / "summary.json", summary)
            successes = sum(row["evaluation"]["success"] for row in summary["tasks"])
            summary.update(tasks_evaluated=len(tasks), success_count=successes,
                           success_rate=successes / len(tasks), seed_derivation="base_seed + task_index",
                           calibration_bounds=model.calibration_bounds,
                           calibration_resolution=model.calibration_resolution)
        summary.update(status="completed", actual_device=str(model.device), actual_dtype=str(model.dtype))
    except BaseException as exc:
        summary.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                       error=f"{type(exc).__name__}: {exc}")
        (directory / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise
    finally:
        summary.update(finished_at_utc=_utc(), wall_time_seconds=time.perf_counter() - started,
                       source_unchanged_during_run=bool(package_before) and package_before == source_hashes())
        write_json(directory / "summary.json", summary)
        write_json(directory / "manifest.json", {
            "schema": "cmnav.spatial_gcml_artifacts.v1", "operation": operation,
            "status": summary["status"], "inputs": input_identities,
            "artifact_sha256": {str(path.relative_to(directory)): sha256_file(path)
                                for path in sorted(directory.rglob("*"))
                                if path.is_file() and path.name != "manifest.json"},
        })
    print(f"Spatial GCML {operation} artifacts: {directory}", flush=True)
    return directory


def calibrate_main(argv: list[str] | None = None) -> int:
    parser = _base_parser("Calibrate spatial GCML W over known 2D bounds; no trajectory training")
    parser.add_argument("--n-grid-cells", type=int, default=1000)
    parser.add_argument("--retained-fraction", type=float, default=0.1)
    parser.add_argument("--scale-min", type=float, default=0.02)
    parser.add_argument("--scale-max", type=float, default=8.0)
    parser.add_argument("--phase-bounds", type=float, nargs=4, default=(0.0, 0.0, 4.0, 4.0))
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--resolution", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=1024)
    _run(parser.parse_args(argv), "calibrate")
    return 0


def plan_main(argv: list[str] | None = None) -> int:
    parser = _base_parser("Plan independent tasks using calibrated spatial GCML and explicit geometry")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--candidate-count", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=2000)
    parser.add_argument("--step-size", type=float, default=0.05)
    parser.add_argument("--goal-tolerance", type=float, default=0.1)
    parser.add_argument("--noise-std", type=float, default=30.0)
    parser.add_argument("--stall-steps", type=int, default=40)
    parser.add_argument("--shorten-factors", type=float, nargs="+", default=(0.5, 0.25, 0.1))
    parser.add_argument("--no-trace", action="store_true")
    parser.add_argument("--no-sliding", action="store_true")
    _run(parser.parse_args(argv), "plan")
    return 0
